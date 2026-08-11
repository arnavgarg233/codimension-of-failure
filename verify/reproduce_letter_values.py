#!/usr/bin/env python
"""End-to-end reproduction of every load-bearing number in the manuscript.

Six stages, all fail-closed:

  1. environment      the interpreter and library versions are the receipted ones
  2. inputs           every banked input matches data/SHA256SUMS.txt
  3. producers        every producer file matches its pinned digest
  4. recompute        each producer runs twice into scratch and must agree
  5. compare          all frozen values in verify/expected_values.json are
                      recomputed or re-read and compared, exactly or inside a
                      stated absolute tolerance
  6. cross-check      each fresh producer output is compared leaf by leaf with
                      the sealed CANON reference output; the only permitted
                      differences are recorded absolute path strings and the
                      digests that are functions of them, and the banked digest
                      must be reproduced after substituting the paths back

Exit status is 0 only when every stage passes. A receipt is written to
results/reproduce/ and the transcript is printed to stdout.

Usage:
    reproduce_letter_values.py --scratch DIR [--receipt-dir DIR] [--quick]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
DATA = REPO / "data"
REFERENCE = REPO / "results" / "reference"

REQUIRED_ENVIRONMENT = {
    "python": "3.13.14",
    "numpy": "2.4.6",
    "pandas": "3.0.5",
    "pyarrow": "25.0.0",
    "scipy": "1.18.0",
}

PRODUCERS = {
    "annealing_capture_ladder": REPO / "producers/panels/recompute_annealing_capture_ladder.py",
    "conditioning": REPO / "producers/conditioning/codim_conditioning_test.py",
    "matched_volume_blob": REPO / "producers/panels/recompute_matched_volume_blob.py",
    "pooled_softmax": REPO / "producers/pooled_softmax/pooled_softmax_producer.py",
    "unedited_mechanics_price": REPO / "producers/mechanics/recompute_unedited_mechanics_price.py",
}
REFERENCE_OUTPUT = {
    "annealing_capture_ladder": REFERENCE / "panels/annealing_capture_ladder_run1.json",
    "matched_volume_blob": REFERENCE / "panels/matched_volume_blob_comparison_run1.json",
    "pooled_softmax": REFERENCE / "pooled_softmax/run1_pooled_softmax_result.json",
}


class Failure(RuntimeError):
    """Fail-closed verification error."""


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def resolve_pointer(root: object, pointer: str) -> object:
    node = root
    for part in pointer.split("/"):
        if part == "":
            continue
        if isinstance(node, list):
            node = node[int(part)]
        else:
            node = node[part]
    return node


def leaf_differences(left: object, right: object, path: str = "", out=None) -> list:
    if out is None:
        out = []
    if type(left) is not type(right):
        out.append((path, left, right))
        return out
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                out.append((path + "/" + key, left.get(key, "<missing>"), right.get(key, "<missing>")))
            else:
                leaf_differences(left[key], right[key], path + "/" + key, out)
    elif isinstance(left, list):
        if len(left) != len(right):
            out.append((path, f"length {len(left)}", f"length {len(right)}"))
        else:
            for index, (a, b) in enumerate(zip(left, right)):
                leaf_differences(a, b, f"{path}/{index}", out)
    elif left != right:
        out.append((path, left, right))
    return out


def substitute_paths(value: object, mapping: dict[str, str]) -> object:
    """Replace recorded absolute path strings, longest prefix first."""
    if isinstance(value, dict):
        return {key: substitute_paths(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [substitute_paths(item, mapping) for item in value]
    if isinstance(value, str):
        for source in sorted(mapping, key=len, reverse=True):
            if value.startswith(source):
                return mapping[source] + value[len(source):]
    return value


# --------------------------------------------------------------------------- #
# stage 1: environment
# --------------------------------------------------------------------------- #


def check_environment(report: list[str]) -> dict:
    import numpy
    import pandas
    import pyarrow
    import scipy

    observed = {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "pyarrow": pyarrow.__version__,
        "scipy": scipy.__version__,
    }
    mismatched = {
        name: {"required": REQUIRED_ENVIRONMENT[name], "observed": observed[name]}
        for name in REQUIRED_ENVIRONMENT
        if observed[name] != REQUIRED_ENVIRONMENT[name]
    }
    report.append("STAGE 1  environment")
    for name, version in observed.items():
        flag = "ok " if name not in mismatched else "BAD"
        report.append(f"  {flag} {name:8s} {version:10s} required {REQUIRED_ENVIRONMENT[name]}")
    report.append(f"  platform {platform.platform()}")
    if mismatched:
        raise Failure(f"environment mismatch: {mismatched}")
    return {"status": "PASS", "observed": observed, "required": REQUIRED_ENVIRONMENT}


# --------------------------------------------------------------------------- #
# stage 2: banked inputs
# --------------------------------------------------------------------------- #


def check_inputs(report: list[str]) -> dict:
    lines = (DATA / "SHA256SUMS.txt").read_text().splitlines()
    checked = 0
    failed = []
    for line in lines:
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = REPO / relative
        if not path.is_file():
            failed.append({"path": relative, "reason": "missing"})
            continue
        digest = sha256_file(path)
        if digest != expected:
            failed.append({"path": relative, "expected": expected, "observed": digest})
        else:
            checked += 1
    provenance = json.loads((REPO / "PROVENANCE.json").read_text())
    banked = [record for record in provenance["files"] if record["class"] == "banked_input"]
    total = sum(record["bytes"] for record in banked)
    report.append("STAGE 2  banked inputs")
    report.append(f"  {checked} of {len(banked)} input files match data/SHA256SUMS.txt")
    report.append(f"  total input bytes {total}")
    if failed or checked != len(banked):
        raise Failure(f"banked input verification failed: {failed}")
    return {"status": "PASS", "n_files": checked, "total_bytes": total}


# --------------------------------------------------------------------------- #
# stage 3: producer identity
# --------------------------------------------------------------------------- #


def check_producers(expected: dict, report: list[str]) -> dict:
    pinned = expected["producer_sha256"]
    observed = {}
    failed = []
    for relative, digest in sorted(pinned.items()):
        path = REPO / relative
        actual = sha256_file(path)
        observed[relative] = actual
        if actual != digest:
            failed.append({"path": relative, "expected": digest, "observed": actual})
    report.append("STAGE 3  producer identity")
    for relative, digest in sorted(observed.items()):
        report.append(f"  ok  {digest}  {relative}")
    if failed:
        raise Failure(f"producer digest mismatch: {failed}")
    return {"status": "PASS", "producer_sha256": observed}


# --------------------------------------------------------------------------- #
# stage 4: run every producer twice
# --------------------------------------------------------------------------- #


def producer_command(name: str, output: pathlib.Path, permutations: int | None) -> list[str]:
    if name == "annealing_capture_ladder":
        return [
            sys.executable,
            str(PRODUCERS[name]),
            "--input-dir",
            str(DATA / "results/plane_selection_scaleup"),
            "--deep-input",
            str(DATA / "results/plane_selection_scaleup/depth_t0035.parquet"),
            "--output",
            str(output),
        ]
    if name == "conditioning":
        return [sys.executable, str(PRODUCERS[name]), "--output", str(output)]
    if name == "unedited_mechanics_price":
        return [
            sys.executable,
            str(PRODUCERS[name]),
            "--checkpoints",
            str(DATA / "mechanics_price/shears"),
            "--deposit",
            str(DATA / "results/plane_selector.parquet"),
            "--banked",
            str(DATA / "mechanics_price/unedited_mechanics_baseline.json"),
            "--output",
            str(output),
        ]
    if name == "matched_volume_blob":
        return [
            sys.executable,
            str(PRODUCERS[name]),
            "--map",
            str(DATA / "results/controllability/controllability_map.parquet"),
            "--scores",
            str(DATA / "results/controllability/controllability_incumbent_scores.parquet"),
            "--output",
            str(output),
        ]
    if name == "pooled_softmax":
        command = [
            sys.executable,
            str(HERE / "run_pooled_softmax.py"),
            "--output-dir",
            str(output.parent),
            "--tag",
            output.name.split("_pooled_softmax_result.json")[0],
            "--data",
            str(DATA),
        ]
        if permutations is not None:
            command += ["--n-permutations", str(permutations)]
        return command
    raise Failure(f"unknown producer {name}")


def run_producers(scratch: pathlib.Path, permutations: int | None, report: list[str]) -> dict:
    report.append("STAGE 4  deterministic recomputation, two runs each")
    outputs: dict[str, dict] = {}
    summary: dict[str, dict] = {}
    for name in (
        "annealing_capture_ladder",
        "conditioning",
        "matched_volume_blob",
        "pooled_softmax",
        "unedited_mechanics_price",
    ):
        runs = []
        loaded = []
        for index in (1, 2):
            if name == "pooled_softmax":
                output = scratch / f"run{index}_pooled_softmax_result.json"
            else:
                output = scratch / f"{name}_run{index}.json"
            started = time.time()
            child_environment = os.environ.copy()
            child_environment["PYTHONDONTWRITEBYTECODE"] = "1"
            child_environment["NUMBA_CACHE_DIR"] = str(scratch / ".numba_cache")
            completed = subprocess.run(
                producer_command(name, output, permutations),
                check=False,
                capture_output=True,
                text=True,
                env=child_environment,
            )
            elapsed = time.time() - started
            if completed.returncode != 0 or not output.is_file():
                raise Failure(
                    f"{name} run {index} failed: rc={completed.returncode} "
                    f"stderr={completed.stderr.strip()[:500]}"
                )
            document = json.loads(output.read_text())
            loaded.append(document)
            runs.append(
                {
                    "run": index,
                    "output": output.name,
                    "sha256": sha256_file(output),
                    "payload_sha256": document.get("payload_sha256")
                    or document.get("output_sha256", {}).get("payload_sha256"),
                    "seconds": round(elapsed, 3),
                }
            )
        payload = loaded[0].get("payload", loaded[0])
        status = payload.get("status") if isinstance(payload, dict) else None
        # The pooled producer's own determinism rule excludes run_meta, which
        # carries the tag and the wall clock; the panels have no such block.
        bodies = [
            {key: value for key, value in document.items() if key != "run_meta"}
            for document in loaded
        ]
        identical = canonical(bodies[0]) == canonical(bodies[1])
        byte_identical = runs[0]["sha256"] == runs[1]["sha256"]
        report.append(
            f"  {name}: status {status}, two runs identical {identical} "
            f"(run_meta excluded), byte-identical {byte_identical}, "
            f"{runs[0]['seconds']}s and {runs[1]['seconds']}s, "
            f"payload {str(runs[0]['payload_sha256'])[:16]}"
        )
        if not identical:
            raise Failure(f"{name} is not deterministic across two runs")
        if status != "VERIFIED":
            raise Failure(f"{name} reported status {status}")
        outputs[name] = loaded[0]
        summary[name] = {
            "status": status,
            "two_runs_identical": identical,
            "two_runs_byte_identical": byte_identical,
            "runs": runs,
        }
    return {"status": "PASS", "producers": summary, "_outputs": outputs}


# --------------------------------------------------------------------------- #
# stage 5: value comparison
# --------------------------------------------------------------------------- #


def derive(name: str) -> dict[str, object]:
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon

    if name == "prospective_plane_selector_wilcoxon":
        frame = pd.read_parquet(DATA / "results/plane_selector.parquet")
        table = frame.pivot_table(
            index="parent_id", columns="arm", values="abs_placement_error", aggfunc="first"
        )
        difference = (
            table["high_softness_plane"] - table["low_softness_plane"]
        ).to_numpy(dtype=np.float64)
        if len(difference) != 30 or not np.all(np.isfinite(difference)):
            raise Failure("prospective selector table is not 30 finite paired differences")
        test = wilcoxon(difference, alternative="less")
        return {
            "median": float(np.median(difference)),
            "p_value": float(test.pvalue),
            "n_favouring_high": int((difference < 0).sum()),
            "n_glasses": int(len(difference)),
        }
    if name == "ceiling_paired_oracle_minus_blind":
        frame = pd.read_parquet(
            DATA / "stage0/consolidation_ceiling/glass_comparison.parquet"
        ).sort_values("parent_index").reset_index(drop=True)
        if len(frame) != 60 or frame["parent_id"].nunique() != 60:
            raise Failure("ceiling glass comparison is not exactly 60 distinct parent glasses")
        paired = (
            frame["oracle_error"].to_numpy(dtype=np.float64)
            - frame["blind_error"].to_numpy(dtype=np.float64)
        )
        if not np.all(np.isfinite(paired)):
            raise Failure("ceiling paired differences are not all finite")
        # The banked B7 rebuild draws one 100000 x 60 index block at seed
        # 20260731 and takes the median of the paired differences per resample.
        generator = np.random.default_rng(20260731)
        indices = generator.integers(0, 60, size=(100000, 60))
        samples = np.median(paired[indices], axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
        ordered = np.sort(paired)
        return {
            "median": float(np.median(paired)),
            "ci_low": float(low),
            "ci_high": float(high),
            "n_glasses": int(len(paired)),
            "n_favouring_oracle": int((paired < 0).sum()),
            "sorted_differences_sha256": hashlib.sha256(
                canonical([float(value) for value in ordered]).encode("utf-8")
            ).hexdigest(),
        }
    if name in ("controllability_capture_mean", "controllability_chance_mean"):
        frame = pd.read_parquet(DATA / "results/controllability/controllability_map.parquet")
        if len(frame) != 1080 or frame["parent_index"].nunique() != 30:
            raise Failure("controllability map is not 1080 rows over 30 parents")
        column = "captured" if name.endswith("capture_mean") else "capture_chance"
        return {"mean": float(frame[column].mean())}
    raise Failure(f"unknown derivation {name}")


DERIVED_FIELD = {
    "F3.prospective_median_high_minus_low": ("prospective_plane_selector_wilcoxon", "median"),
    "F3.prospective_wilcoxon_p": ("prospective_plane_selector_wilcoxon", "p_value"),
    "F3.prospective_glasses_favouring_high": ("prospective_plane_selector_wilcoxon", "n_favouring_high"),
    "F1.capture_rate_interventions": ("controllability_capture_mean", "mean"),
    "F1.capture_chance_interventions": ("controllability_chance_mean", "mean"),
    "F4.paired_median_oracle_minus_blind": ("ceiling_paired_oracle_minus_blind", "median"),
    "F4.paired_median_ci_low": ("ceiling_paired_oracle_minus_blind", "ci_low"),
    "F4.paired_median_ci_high": ("ceiling_paired_oracle_minus_blind", "ci_high"),
    "F4.paired_n_glasses": ("ceiling_paired_oracle_minus_blind", "n_glasses"),
    "F4.paired_glasses_favouring_oracle": ("ceiling_paired_oracle_minus_blind", "n_favouring_oracle"),
    "F4.paired_sorted_differences_sha256": (
        "ceiling_paired_oracle_minus_blind",
        "sorted_differences_sha256",
    ),
}


def parquet_cell(path: pathlib.Path, selector: dict) -> float:
    import pandas as pd

    frame = pd.read_parquet(path)
    mask = pd.Series(True, index=frame.index)
    for key, wanted in selector.items():
        if key == "column":
            continue
        mask &= frame[key] == wanted
    matched = frame.loc[mask, selector["column"]]
    if len(matched) != 1:
        raise Failure(f"selector {selector} matched {len(matched)} rows in {path.name}")
    return float(matched.iloc[0])


def compare_values(expected: dict, outputs: dict, report: list[str]) -> dict:
    derived_cache: dict[str, dict] = {}
    json_cache: dict[str, object] = {}
    records = []
    failures = []
    lines: list[str] = []
    for entry in expected["values"]:
        kind = entry["source_kind"]
        if kind == "producer_json":
            observed = resolve_pointer(outputs[entry["producer"]].get("payload", outputs[entry["producer"]]), entry["json_pointer"])
            source = f"{entry['producer']} (recomputed)"
        elif kind == "banked_json":
            path = entry["path"]
            if path not in json_cache:
                json_cache[path] = json.loads((REPO / path).read_text())
            observed = resolve_pointer(json_cache[path], entry["json_pointer"])
            source = f"{path} (read)"
        elif kind == "banked_parquet_cell":
            observed = parquet_cell(REPO / entry["path"], entry["selector"])
            source = f"{entry['path']} (read)"
        elif kind == "derived":
            name, field = DERIVED_FIELD[entry["id"]]
            if name not in derived_cache:
                derived_cache[name] = derive(name)
            observed = derived_cache[name][field]
            source = f"{entry['path']} (recomputed)"
        else:
            raise Failure(f"unknown source_kind {kind}")

        if "scale" in entry:
            observed = float(observed) * float(entry["scale"])
            source += f" (scaled by {entry['scale']:g})"

        wanted = entry["value"]
        if entry["match"] == "exact":
            ok = observed == wanted
            detail = "exact"
        else:
            tolerance = float(entry["absolute_tolerance"])
            ok = abs(float(observed) - float(wanted)) <= tolerance
            detail = f"|delta| <= {tolerance:g}"
        records.append(
            {
                "id": entry["id"],
                "figure": entry["figure"],
                "expected": wanted,
                "observed": observed,
                "match": entry["match"],
                "source": source,
                "passed": bool(ok),
            }
        )
        if not ok:
            failures.append(records[-1])
        lines.append(
            f"  {'ok ' if ok else 'BAD'} {entry['id']:52s} {observed!r:26s} {detail:20s} {source}"
        )
    n_recomputed = sum(1 for record in records if "recomputed" in record["source"])
    report.append("")
    report.append(
        f"STAGE 5  frozen values: {len(records)} checked, {len(records) - len(failures)} passed, "
        f"{len(failures)} failed ({n_recomputed} recomputed from raw tables, "
        f"{len(records) - n_recomputed} re-read from banked receipts)"
    )
    report.extend(lines)
    if failures:
        raise Failure(f"{len(failures)} frozen values did not reproduce: {failures[:5]}")
    return {
        "status": "PASS",
        "n_values": len(records),
        "n_recomputed": n_recomputed,
        "n_read": len(records) - n_recomputed,
        "values": records,
    }


# --------------------------------------------------------------------------- #
# stage 6: cross-check against the sealed CANON reference outputs
# --------------------------------------------------------------------------- #


def cross_check(outputs: dict, report: list[str]) -> dict:
    """Compare each fresh producer output with the sealed CANON reference output.

    The producers record the absolute path of every input and of themselves, so a
    release-tree run cannot reproduce the banked file digests by construction. The
    check therefore admits exactly one class of difference: a leaf whose fresh
    value is an absolute path inside this release tree and whose banked value is
    some other absolute path. Every numeric, integer, boolean, count and free-text
    leaf must be identical. Those admitted path strings are then substituted back
    to the banked strings and the banked payload digest is recomputed with the
    producer's own formula, which must return the banked digest exactly.
    """
    report.append("")
    report.append("STAGE 6  cross-check against the sealed CANON producer outputs")
    release_prefix = str(REPO) + "/"
    summary = {}
    for name in REFERENCE_OUTPUT:
        fresh = outputs[name]
        reference = json.loads(REFERENCE_OUTPUT[name].read_text())
        if name == "pooled_softmax":
            fresh_body, reference_body = fresh["payload"], reference["payload"]
            banked_digest = reference["payload_sha256"]
            trailing = ""
        else:
            fresh_body = {k: v for k, v in fresh.items() if k != "output_sha256"}
            reference_body = {k: v for k, v in reference.items() if k != "output_sha256"}
            banked_digest = reference["output_sha256"]["payload_sha256"]
            trailing = "\n"

        differences = leaf_differences(fresh_body, reference_body)
        mapping: dict[str, str] = {}
        non_path = []
        for pointer, left, right in differences:
            admissible = (
                isinstance(left, str)
                and isinstance(right, str)
                and left.startswith(release_prefix)
                and right.startswith("/")
            )
            if admissible:
                mapping[left] = right
            else:
                non_path.append((pointer, left, right))

        recomputed = hashlib.sha256(
            (canonical(substitute_paths(fresh_body, mapping)) + trailing).encode("utf-8")
        ).hexdigest()
        digest_ok = recomputed == banked_digest
        report.append(
            f"  {name}: {len(differences)} differing leaves, {len(mapping)} of them "
            f"recorded absolute paths, {len(non_path)} other differences; banked "
            f"payload digest reproduced after path substitution: {digest_ok} "
            f"({banked_digest[:16]})"
        )
        for pointer, left, right in non_path:
            report.append(f"      BAD non-path difference at {pointer}: {left!r} vs {right!r}")
        if non_path or not digest_ok:
            raise Failure(
                f"{name} does not reproduce the sealed CANON output: "
                f"{len(non_path)} non-path differences, digest_ok={digest_ok}"
            )
        summary[name] = {
            "reference": str(REFERENCE_OUTPUT[name].relative_to(REPO)),
            "reference_sha256": sha256_file(REFERENCE_OUTPUT[name]),
            "n_differing_leaves": len(differences),
            "n_recorded_path_differences": len(mapping),
            "n_other_differences": 0,
            "banked_payload_sha256": banked_digest,
            "banked_payload_sha256_reproduced_after_path_substitution": digest_ok,
        }
    return {"status": "PASS", "producers": summary}


# --------------------------------------------------------------------------- #


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", required=True, help="empty scratch directory for producer output")
    parser.add_argument("--receipt-dir", default=str(REPO / "results/reproduce"))
    parser.add_argument(
        "--quick",
        action="store_true",
        help="reduce the pooled permutation null to 200 draws; the pooled slope and "
        "the panels stay exact but the permutation p value will not match, so this "
        "mode is for smoke testing only and always reports NOT_A_VALID_REPRODUCTION",
    )
    args = parser.parse_args(argv)

    scratch = pathlib.Path(args.scratch).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    if any(scratch.iterdir()):
        raise SystemExit(f"scratch directory is not empty: {scratch}")

    expected = json.loads((HERE / "expected_values.json").read_text())
    report: list[str] = []
    started = time.time()
    stages: dict[str, object] = {}
    status = "VERIFIED"
    blocker = None
    try:
        stages["environment"] = check_environment(report)
        report.append("")
        stages["inputs"] = check_inputs(report)
        report.append("")
        stages["producers"] = check_producers(expected, report)
        recomputation = run_producers(scratch, 200 if args.quick else None, report)
        outputs = recomputation.pop("_outputs")
        stages["recomputation"] = recomputation
        stages["values"] = compare_values(expected, outputs, report)
        stages["cross_check"] = cross_check(outputs, report)
    except Failure as failure:
        status = "FAILED"
        blocker = str(failure)
        report.append("")
        report.append(f"BLOCKER  {blocker}")
    if args.quick and status == "VERIFIED":
        status = "NOT_A_VALID_REPRODUCTION"
        blocker = "--quick was used, so the permutation null is not the frozen 10000-draw protocol"

    elapsed = round(time.time() - started, 3)
    report.append("")
    report.append(f"RESULT   {status} in {elapsed}s")
    text = "\n".join(report) + "\n"
    print(text, end="")

    receipt_dir = pathlib.Path(args.receipt_dir).resolve()
    receipt_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "kind": "a071_prl_release_reproduction_receipt",
        "schema_version": "1.0.0",
        "status": status,
        "blocker": blocker,
        "elapsed_seconds": elapsed,
        "scratch": str(scratch),
        "quick_mode": bool(args.quick),
        "expected_values_sha256": sha256_file(HERE / "expected_values.json"),
        "stages": stages,
    }
    (receipt_dir / "reproduce_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (receipt_dir / "reproduce_transcript.txt").write_text(text, encoding="utf-8")
    return 0 if status == "VERIFIED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
