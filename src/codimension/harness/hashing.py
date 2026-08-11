"""Content hashing for configuration dictionaries and on-disk files.

Every artifact written through :mod:`codimension.harness.registry` carries the SHA-256
of the configuration mapping that produced it, so a table can be matched back
to the exact parameter set it came from. The config digest is taken over a
canonical JSON encoding (sorted keys, no whitespace) so that two mappings that
differ only in key order hash identically.
"""

from __future__ import annotations

import hashlib
import json
import pathlib

_CHUNK = 1 << 20


def sha256_file(path: pathlib.Path) -> str:
    """SHA-256 of a file's bytes, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(obj: dict) -> str:
    """SHA-256 of a mapping's canonical JSON encoding (key-order invariant)."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()
