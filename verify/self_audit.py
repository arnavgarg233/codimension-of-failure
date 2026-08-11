#!/usr/bin/env python
"""Repository self-audit for the codimension-of-failure code and data release.

Reports, and fails closed on, the following:

  inventory      file count and total size, broken down by top-level directory
  integrity      every file matches MANIFEST.sha256
  provenance     every file is classified in PROVENANCE.json; any file without
                 provenance is listed by name
  reachability   every shipped Python module is reachable from a declared entry
                 point; modules reachable only from a data-generation driver are
                 reported separately, and unreachable modules are dead code
  unused imports every shipped Python file is checked for imported names that
                 the file never uses
  hygiene        no bytecode cache, no symlink, no empty directory, no
                 writable-by-others file; version-control metadata is expected,
                 because the release is published as a git repository, and is
                 excluded from the audit rather than flagged
  claim surface  the operative claim set is exactly verify/expected_values.json;
                 superseded quantities that survive as strings inside immutable
                 banked artifacts or upstream docstrings are disclosed, not
                 silently carried as claims

Usage:
    self_audit.py [--json PATH]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import stat

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
SRC = REPO / "src"

#: Declared entry points. The manuscript's reproduce path is what verify/ executes;
#: the generation path is what produced each shipped banked artifact.
REPRODUCE_ENTRY_POINTS = (
    "verify/reproduce_letter_values.py",
    "verify/run_pooled_softmax.py",
    "verify/self_audit.py",
    "producers/pooled_softmax/pooled_softmax_producer.py",
    "producers/conditioning/codim_conditioning_test.py",
    "producers/closure/recompute_release_closure.py",
    "producers/panels/recompute_annealing_capture_ladder.py",
    "producers/panels/recompute_matched_volume_blob.py",
    "producers/mechanics/recompute_unedited_mechanics_price.py",
    "tests/test_release.py",
)
GENERATION_ENTRY_POINTS = (
    "scripts/unedited_mechanics_producer.py",
    "scripts/scaleup_campaign.py",
    "scripts/hitrate_campaign.py",
    "scripts/a071_m02_evt_stage0.py",
    "scripts/a071_mechanics_stage0.py",
    "scripts/a071_parity_stage0.py",
    "scripts/a071_u1_stage0.py",
)

#: Values the project's evidence audit excluded from use. They must not appear in any
#: file authored for this release. Where they survive inside an immutable banked
#: artifact or an upstream docstring, the audit discloses the exact location.
SUPERSEDED_STRINGS = ("+0.242", "0.3506", "0.1221", "31.3 nats")
RELEASE_AUTHORED_CLASS = "release_authored"

#: Version-control metadata directories. The release is published as a git
#: repository, so these are expected in a working tree and are excluded from the
#: audit rather than treated as contamination.
VCS_DIRECTORIES = frozenset({".git", ".hg", ".svn"})


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def in_vcs_metadata(path: pathlib.Path) -> bool:
    """True for anything inside a version-control metadata directory.

    The release is distributed as a git repository, so a working tree carries
    .git/ and a checkout may carry .hg/ or .svn/. That metadata is not part of
    the release and is excluded from every count, digest and hygiene check
    below.
    """
    return bool(VCS_DIRECTORIES.intersection(path.relative_to(REPO).parts))


def all_files() -> list[pathlib.Path]:
    return sorted(
        path
        for path in REPO.rglob("*")
        if path.is_file() and not path.is_symlink() and not in_vcs_metadata(path)
    )


def relative(path: pathlib.Path) -> str:
    return str(path.relative_to(REPO))


# --------------------------------------------------------------------------- #
# module reachability
# --------------------------------------------------------------------------- #


def module_path(module: str) -> pathlib.Path | None:
    candidate = SRC / (module.replace(".", "/") + ".py")
    if candidate.is_file():
        return candidate
    package = SRC / module.replace(".", "/") / "__init__.py"
    if package.is_file():
        return package
    return None


def imported_modules(path: pathlib.Path) -> set[str]:
    names: set[str] = set()
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                package = (
                    str(base.relative_to(SRC)).replace("/", ".") if base != SRC else ""
                )
                module = f"{package}.{node.module}" if node.module else package
            else:
                module = node.module or ""
            if module:
                names.add(module)
                for alias in node.names:
                    names.add(f"{module}.{alias.name}")
    return names


def sibling_script(path: pathlib.Path, module: str) -> pathlib.Path | None:
    candidate = path.parent / (module.split(".")[0] + ".py")
    return candidate if candidate.is_file() else None


def package_initialisers(path: pathlib.Path) -> list[pathlib.Path]:
    """Every ``__init__.py`` Python must import to reach ``path``."""
    found = []
    directory = path.parent
    while SRC in directory.parents or directory == SRC:
        candidate = directory / "__init__.py"
        if candidate.is_file():
            found.append(candidate)
        if directory == SRC:
            break
        directory = directory.parent
    return found


def reachable(entry_points) -> set[str]:
    seen: set[str] = set()
    queue = [REPO / entry for entry in entry_points]
    while queue:
        current = queue.pop()
        key = relative(current)
        if key in seen:
            continue
        seen.add(key)
        for initialiser in package_initialisers(current):
            if relative(initialiser) not in seen:
                queue.append(initialiser)
        for module in imported_modules(current):
            target = None
            if module.startswith(("codimension", "a071_xfield")):
                target = module_path(module)
                if target is None and "." in module:
                    target = module_path(module.rsplit(".", 1)[0])
            elif current.parent in (REPO / "scripts", REPO / "verify"):
                target = sibling_script(current, module)
            if target is not None and relative(target) not in seen:
                queue.append(target)
    return seen


def unused_imports(path: pathlib.Path) -> list[str]:
    source = path.read_text()
    source_lines = source.splitlines()
    tree = ast.parse(source, filename=str(path))
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            # A __future__ import is a compiler directive, not a bound name, and
            # an import the author marked noqa is a declared side-effect import.
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                continue
            line = source_lines[node.lineno - 1] if node.lineno <= len(source_lines) else ""
            if "noqa" in line:
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name.split(".")[0]
                bound[local] = alias.asname or alias.name
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            target = node
            while isinstance(target, ast.Attribute):
                target = target.value
            if isinstance(target, ast.Name):
                used.add(target.id)
    exported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        for element in node.value.elts:
                            if isinstance(element, ast.Constant) and isinstance(element.value, str):
                                exported.add(element.value)
    return sorted(
        name for name in bound if name not in used and name not in exported
    )


# --------------------------------------------------------------------------- #


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default=str(REPO / "results/reproduce/self_audit.json"))
    args = parser.parse_args(argv)

    lines: list[str] = []
    blockers: list[str] = []
    files = all_files()
    generated_prefixes = ("results/reproduce/",)

    # ---- inventory --------------------------------------------------------
    # The per-directory table counts only the files that ship. The transcripts
    # under results/reproduce/ are rewritten by every run, so they are counted
    # separately and their size is never quoted as part of the release size.
    by_directory: dict[str, dict[str, int]] = {}
    total_bytes = 0
    shipped_bytes = 0
    shipped = 0
    for path in files:
        name = relative(path)
        size = path.stat().st_size
        total_bytes += size
        if name.startswith(generated_prefixes):
            continue
        shipped += 1
        shipped_bytes += size
        top = name.split("/")[0] if "/" in name else "(root)"
        entry = by_directory.setdefault(top, {"files": 0, "bytes": 0})
        entry["files"] += 1
        entry["bytes"] += size
    n_generated = len(files) - shipped
    lines.append("INVENTORY")
    lines.append(
        f"  {shipped} shipped files, {shipped_bytes} bytes "
        f"({shipped_bytes / 1048576:.2f} MiB), plus {n_generated} regenerated "
        f"receipt files; {len(files)} files and {total_bytes} bytes on disk"
    )
    for name in sorted(by_directory):
        entry = by_directory[name]
        lines.append(
            f"    {name:12s} {entry['files']:4d} files  {entry['bytes']:10d} bytes"
        )

    # ---- integrity --------------------------------------------------------
    manifest_path = REPO / "MANIFEST.sha256"
    manifest: dict[str, str] = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text().splitlines():
            if line.strip():
                digest, name = line.split("  ", 1)
                manifest[name] = digest
    mismatched = []
    unlisted = []
    for path in files:
        name = relative(path)
        if name == "MANIFEST.sha256" or name.startswith(generated_prefixes):
            continue
        if name not in manifest:
            unlisted.append(name)
        elif sha256_file(path) != manifest[name]:
            mismatched.append(name)
    missing = [name for name in manifest if not (REPO / name).is_file()]
    lines.append("")
    lines.append("INTEGRITY")
    lines.append(
        f"  MANIFEST.sha256 lists {len(manifest)} files; {len(mismatched)} digest "
        f"mismatches, {len(unlisted)} files not listed, {len(missing)} listed but absent"
    )
    for name in mismatched + unlisted + missing:
        lines.append(f"    BAD {name}")
    if mismatched or unlisted or missing:
        blockers.append("MANIFEST.sha256 does not describe the tree exactly")

    # ---- provenance -------------------------------------------------------
    provenance = json.loads((REPO / "PROVENANCE.json").read_text())
    classified = {record["path"]: record for record in provenance["files"]}
    no_provenance = [
        relative(path)
        for path in files
        if relative(path) not in classified
        and not relative(path).startswith(generated_prefixes)
    ]
    counts: dict[str, int] = {}
    for record in classified.values():
        counts[record["class"]] = counts.get(record["class"], 0) + 1
    lines.append("")
    lines.append("PROVENANCE")
    lines.append(f"  {len(classified)} files carry an explicit provenance record")
    for name in sorted(counts):
        lines.append(f"    {name:20s} {counts[name]:4d}")
    generated = [relative(p) for p in files if relative(p).startswith(generated_prefixes)]
    lines.append(
        f"    {'generated_receipt':20s} {len(generated):4d}  written by reproduce.sh, not provenance bearing"
    )
    lines.append(f"  files lacking provenance: {len(no_provenance)}")
    for name in no_provenance:
        lines.append(f"    BAD {name}")
    if no_provenance:
        blockers.append(f"{len(no_provenance)} files have no provenance record")
    provenance_mismatched = []
    provenance_checked = 0
    for name, record in sorted(classified.items()):
        if record.get("sha256") is None:
            continue
        path = REPO / name
        if not path.is_file() or sha256_file(path) != record["sha256"]:
            provenance_mismatched.append(name)
        else:
            provenance_checked += 1
    self_referential = sorted(
        name for name, record in classified.items() if record.get("sha256") is None
    )
    lines.append(
        f"  provenance digests verified: {provenance_checked}, mismatched "
        f"{len(provenance_mismatched)}; {len(self_referential)} self-referential entries "
        f"carry no digest ({', '.join(self_referential)})"
    )
    for name in provenance_mismatched:
        lines.append(f"    BAD provenance digest mismatch: {name}")
    if provenance_mismatched:
        blockers.append(f"{len(provenance_mismatched)} provenance digests do not match")

    # ---- reachability -----------------------------------------------------
    python_files = sorted(
        relative(path)
        for path in files
        if path.suffix == ".py"
    )
    reproduce_set = reachable(REPRODUCE_ENTRY_POINTS)
    generation_set = reachable(GENERATION_ENTRY_POINTS)
    unreachable = sorted(
        name for name in python_files if name not in reproduce_set | generation_set
    )
    generation_only = sorted(
        name
        for name in python_files
        if name in generation_set and name not in reproduce_set
    )
    lines.append("")
    lines.append("REACHABILITY")
    lines.append(f"  {len(python_files)} Python files shipped")
    lines.append(
        f"    on the manuscript's reproduce path             "
        f"{len([n for n in python_files if n in reproduce_set]):4d}"
    )
    lines.append(f"    on the data-generation path only               {len(generation_only):4d}")
    lines.append(f"    unreachable from any declared entry point     {len(unreachable):4d}")
    for name in generation_only:
        lines.append(f"    gen  {name}")
    for name in unreachable:
        lines.append(f"    BAD  {name}")
    if unreachable:
        blockers.append(f"{len(unreachable)} Python files are dead code")

    # ---- unused imports ---------------------------------------------------
    unused: dict[str, list[str]] = {}
    for name in python_files:
        found = unused_imports(REPO / name)
        if found:
            unused[name] = found
    authored_unused = {
        name: found
        for name, found in unused.items()
        if classified.get(name, {}).get("class") == RELEASE_AUTHORED_CLASS
    }
    upstream_unused = {name: found for name, found in unused.items() if name not in authored_unused}
    lines.append("")
    lines.append("UNUSED IMPORTS")
    lines.append(
        f"  {len(unused)} of {len(python_files)} Python files carry an unused import: "
        f"{len(authored_unused)} authored for this release, {len(upstream_unused)} in a "
        f"byte-identical upstream copy"
    )
    for name in sorted(authored_unused):
        lines.append(f"    BAD {name}: {', '.join(authored_unused[name])}")
    for name in sorted(upstream_unused):
        lines.append(
            f"    upstream {name}: {', '.join(upstream_unused[name])} "
            f"(not edited; editing would break byte-identity with its origin)"
        )
    if authored_unused:
        blockers.append(f"{len(authored_unused)} authored Python files carry an unused import")

    # ---- hygiene ----------------------------------------------------------
    caches = [relative(p) for p in files if "__pycache__" in p.parts or p.suffix == ".pyc"]
    vcs = sorted(
        {
            path.relative_to(REPO).parts[0]
            for path in REPO.rglob("*")
            if in_vcs_metadata(path)
        }
    )
    symlinks = [
        str(path.relative_to(REPO))
        for path in REPO.rglob("*")
        if path.is_symlink() and not in_vcs_metadata(path)
    ]
    empty_directories = [
        str(path.relative_to(REPO))
        for path in REPO.rglob("*")
        if path.is_dir()
        and not any(path.iterdir())
        and not in_vcs_metadata(path)
        and not str(path.relative_to(REPO)).startswith(
            tuple(prefix.rstrip("/") for prefix in generated_prefixes)
        )
    ]
    world_writable = [
        relative(path)
        for path in files
        if path.stat().st_mode & stat.S_IWOTH
    ]
    lines.append("")
    lines.append("HYGIENE")
    lines.append(f"  bytecode cache files       {len(caches)}")
    lines.append(
        f"  version-control metadata    {len(vcs)} directories, excluded from the audit"
        + (f" ({', '.join(vcs)})" if vcs else "")
    )
    lines.append(f"  symlinks                    {len(symlinks)}")
    lines.append(f"  empty directories           {len(empty_directories)}")
    lines.append(f"  world-writable files        {len(world_writable)}")
    for group, label in (
        (caches, "bytecode cache"),
        (symlinks, "symlink"),
        (empty_directories, "empty directory"),
        (world_writable, "world-writable file"),
    ):
        for name in group:
            lines.append(f"    BAD {label}: {name}")
    if caches or symlinks or empty_directories or world_writable:
        blockers.append("hygiene check found at least one disallowed path")

    # ---- claim surface ----------------------------------------------------
    expected = json.loads((HERE / "expected_values.json").read_text())
    authored = [
        record["path"]
        for record in provenance["files"]
        if record["class"] == RELEASE_AUTHORED_CLASS
    ]
    leaked: dict[str, list[str]] = {}
    disclosed: dict[str, list[str]] = {}
    for token in SUPERSEDED_STRINGS:
        needle = token.encode()
        for path in files:
            name = relative(path)
            if name == "verify/self_audit.py" or name.startswith(generated_prefixes):
                continue
            if needle not in path.read_bytes():
                continue
            if name in authored:
                leaked.setdefault(token, []).append(name)
            else:
                disclosed.setdefault(token, []).append(name)
    lines.append("")
    lines.append("CLAIM SURFACE")
    lines.append(
        f"  operative claim set: {expected['n_values']} frozen values in "
        f"verify/expected_values.json, digest {sha256_file(HERE / 'expected_values.json')[:16]}"
    )
    lines.append(f"  files authored for this release: {len(authored)}")
    lines.append(f"  superseded quantities appearing in an authored file: {len(leaked)}")
    for token in sorted(leaked):
        lines.append(f"    BAD {token} in {', '.join(leaked[token])}")
    lines.append(
        f"  superseded quantities surviving as strings inside immutable banked "
        f"artifacts or upstream source docstrings, disclosed and not claimed: {len(disclosed)}"
    )
    for token in sorted(disclosed):
        lines.append(f"    disclosed {token}: {', '.join(disclosed[token])}")
    if leaked:
        blockers.append("a superseded quantity appears in a file authored for this release")

    status = "PASS" if not blockers else "FAIL"
    lines.append("")
    lines.append(f"RESULT   {status}")
    for blocker in blockers:
        lines.append(f"  BLOCKER {blocker}")
    text = "\n".join(lines) + "\n"
    print(text, end="")

    receipt = {
        "kind": "a071_prl_release_self_audit",
        "schema_version": "1.0.0",
        "status": status,
        "blockers": blockers,
        "inventory": {
            "n_shipped_files": shipped,
            "shipped_bytes": shipped_bytes,
            "n_regenerated_receipt_files": n_generated,
            "n_files_on_disk": len(files),
            "total_bytes_on_disk": total_bytes,
            "by_top_level_directory": by_directory,
        },
        "integrity": {
            "manifest_entries": len(manifest),
            "digest_mismatches": mismatched,
            "files_not_listed": unlisted,
            "listed_but_absent": missing,
        },
        "provenance": {
            "classified": len(classified),
            "by_class": counts,
            "generated_receipts": len(generated),
            "files_lacking_provenance": no_provenance,
            "digests_verified": provenance_checked,
            "digest_mismatches": provenance_mismatched,
            "self_referential_without_digest": self_referential,
        },
        "reachability": {
            "n_python_files": len(python_files),
            "reproduce_path": sorted(n for n in python_files if n in reproduce_set),
            "generation_path_only": generation_only,
            "unreachable_dead_code": unreachable,
        },
        "unused_imports": unused,
        "hygiene": {
            "bytecode_cache": caches,
            "version_control_directories_excluded": vcs,
            "symlinks": symlinks,
            "empty_directories": empty_directories,
            "world_writable": world_writable,
        },
        "claim_surface": {
            "n_frozen_values": expected["n_values"],
            "expected_values_sha256": sha256_file(HERE / "expected_values.json"),
            "release_authored_files": authored,
            "superseded_in_authored_files": leaked,
            "superseded_disclosed_in_immutable_or_upstream_files": disclosed,
        },
    }
    out = pathlib.Path(args.json).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out.parent / "self_audit.txt").write_text(text, encoding="utf-8")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
