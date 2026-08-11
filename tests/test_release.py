"""Release contract tests.

These are cheap structural checks that a contributor can run in a second. They
do not replace ``./reproduce.sh all``, which is the authoritative gate: it
recomputes the frozen values and runs the self-audit. What these tests pin is
that the shipped tree still describes itself, that the claim surface is still
exactly 173 values, and that the entry point still offers the documented modes.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

#: Paths that are never part of the shipped tree: version-control metadata, the
#: receipt directory that reproduce.sh rewrites on every run, and the caches and
#: local environments a developer may create in the working tree.
EXCLUDED_PARTS = frozenset(
    {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".ruff_cache"}
)
EXCLUDED_PREFIXES = ("results/reproduce/",)


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def shipped_files() -> list[str]:
    names = []
    for path in REPO.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        name = str(path.relative_to(REPO))
        if EXCLUDED_PARTS.intersection(path.relative_to(REPO).parts):
            continue
        if name.startswith(EXCLUDED_PREFIXES):
            continue
        names.append(name)
    return sorted(names)


def read_manifest() -> dict[str, str]:
    entries = {}
    for line in (REPO / "MANIFEST.sha256").read_text().splitlines():
        if line.strip():
            digest, name = line.split("  ", 1)
            entries[name] = digest
    return entries


def test_manifest_lists_every_shipped_file() -> None:
    manifest = read_manifest()
    listed = set(manifest)
    present = {name for name in shipped_files() if name != "MANIFEST.sha256"}
    assert present - listed == set(), "shipped files missing from MANIFEST.sha256"
    assert listed - present == set(), "MANIFEST.sha256 lists files that are absent"


def test_manifest_digests_match() -> None:
    mismatched = [
        name
        for name, digest in read_manifest().items()
        if sha256_file(REPO / name) != digest
    ]
    assert mismatched == []


def test_banked_inputs_match_their_own_checksums() -> None:
    mismatched = []
    n = 0
    for line in (REPO / "data/SHA256SUMS.txt").read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        n += 1
        if sha256_file(REPO / name) != digest:
            mismatched.append(name)
    assert n == 143
    assert mismatched == []


def test_claim_surface_is_exactly_173_values() -> None:
    expected = json.loads((REPO / "verify/expected_values.json").read_text())
    assert expected["n_values"] == 173
    keys = [value["id"] for value in expected["values"]]
    assert len(keys) == 173
    assert len(set(keys)) == 173


def test_every_shipped_file_carries_provenance() -> None:
    provenance = json.loads((REPO / "PROVENANCE.json").read_text())
    classified = {record["path"] for record in provenance["files"]}
    assert set(shipped_files()) - classified == set()


def test_provenance_digests_match() -> None:
    provenance = json.loads((REPO / "PROVENANCE.json").read_text())
    mismatched = [
        record["path"]
        for record in provenance["files"]
        if record.get("sha256") is not None
        and sha256_file(REPO / record["path"]) != record["sha256"]
    ]
    assert mismatched == []


def test_reproduce_entry_point_declares_its_modes() -> None:
    result = subprocess.run(
        ["bash", str(REPO / "reproduce.sh"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for mode in ("values", "audit", "all", "quick"):
        assert mode in result.stdout


def test_environment_pins_are_the_ones_the_verifier_checks() -> None:
    pinned = {}
    for line in (REPO / "pyproject.toml").read_text().splitlines():
        entry = line.strip()
        if not entry.startswith('"') or "==" not in entry:
            continue
        name, version = entry.strip(",").strip('"').split("==", 1)
        pinned[name.lower()] = version
    assert pinned["numpy"] == "2.4.6"
    assert pinned["pandas"] == "3.0.5"
    assert pinned["pyarrow"] == "25.0.0"
    assert pinned["scipy"] == "1.18.0"
    assert sys.version_info[:2] >= (3, 11)
