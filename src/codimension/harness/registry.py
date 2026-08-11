"""Single chokepoint for artifact writes, stamping validation metadata.

The spec forbids any downstream branch from consuming an artifact without
validation metadata, so every table goes through ``write_table`` and every
read through ``read_table``.
"""

from __future__ import annotations

import datetime as _dt
import pathlib
import subprocess

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from codimension.harness.config import config_hash

REQUIRED_KEYS = (
    "codimension_produced_by",
    "codimension_config_sha256",
    "codimension_rows",
    "codimension_columns",
    "codimension_git_commit",
    "codimension_created_utc",
)


class ValidationError(RuntimeError):
    """Raised when an artifact lacks or contradicts its validation metadata."""


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except Exception:
        return "unknown"


def write_table(
    df: pd.DataFrame,
    path,
    *,
    produced_by: str,
    config: dict,
    extra: dict | None = None,
) -> dict:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "codimension_produced_by": produced_by,
        "codimension_config_sha256": config_hash(config),
        "codimension_rows": str(len(df)),
        "codimension_columns": ",".join(map(str, df.columns)),
        "codimension_git_commit": _git_commit(),
        "codimension_created_utc": _dt.datetime.now(_dt.UTC).isoformat(),
    }
    if extra:
        meta.update({str(k): str(v) for k, v in extra.items()})
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata(
        {
            **(table.schema.metadata or {}),
            **{k.encode(): v.encode() for k, v in meta.items()},
        }
    )
    pq.write_table(table, path, compression="zstd")
    return meta


def read_table(path, *, require_produced_by: str | None = None):
    path = pathlib.Path(path)
    table = pq.read_table(path)
    raw = table.schema.metadata or {}
    meta = {
        k.decode(): v.decode()
        for k, v in raw.items()
        if not k.decode().startswith("pandas")
    }
    missing = [k for k in REQUIRED_KEYS if k not in meta]
    if missing:
        raise ValidationError(
            f"{path} lacks codimension validation metadata: missing {missing}. "
            "Artifacts must be written through codimension.harness.registry.write_table."
        )
    if (
        require_produced_by is not None
        and meta["codimension_produced_by"] != require_produced_by
    ):
        raise ValidationError(
            f"{path} produced_by is {meta['codimension_produced_by']!r}, "
            f"expected {require_produced_by!r}"
        )
    return table.to_pandas(), meta
