#!/usr/bin/env python
"""Path-rebinding launcher for the pooled softmax producer.

``producers/pooled_softmax/pooled_softmax_producer.py`` is shipped byte-identical
to the sealed CANON lane copy, so its input locations are the module-level
constants of that lane and cannot be passed on the command line. This launcher
loads that file without altering a single byte, rebinds the five input constants
to the release ``data/`` tree, and then calls the producer's own ``main``.

Nothing about the computation changes. The producer still pins all fourteen bank
inputs by SHA-256 against ``data/stage0/m02_evt/evt_freeze.json``, still proves
each bank copy value-identical to its Stage-0 repaired source, and still fails
closed on any mismatch.

Usage:
    run_pooled_softmax.py --output-dir DIR [--tag NAME] [--data DIR]
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
PRODUCER = REPO / "producers" / "pooled_softmax" / "pooled_softmax_producer.py"
MODULE_NAME = "a071_pooled_softmax_producer"


def load(data_root: pathlib.Path):
    """Import the sealed producer and bind it to the release data tree."""
    release_src = str(REPO / "src")
    if release_src not in sys.path:
        sys.path.insert(0, release_src)

    # Import the release copy of the frozen Stage-0 statistics path first, so the
    # producer's own ``from codimension.stats import a071_evt`` resolves through
    # sys.modules to this tree and never to some other checkout on the machine.
    import codimension  # noqa: F401
    from codimension.stats import a071_evt  # noqa: F401

    resolved = pathlib.Path(codimension.__file__).resolve()
    if REPO not in resolved.parents:
        raise SystemExit(f"codimension resolved outside the release tree: {resolved}")

    spec = importlib.util.spec_from_file_location(MODULE_NAME, PRODUCER)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load producer: {PRODUCER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)

    stage0 = data_root / "stage0"
    module.BANK = data_root / "m02_bank"
    module.STAGE0 = stage0
    module.EVT_FREEZE = stage0 / "m02_evt" / "evt_freeze.json"
    module.REPAIRED = stage0 / "repaired_inputs"
    module.REPO_SCALEUP = data_root / "results" / "plane_selection_scaleup"
    for name in ("BANK", "EVT_FREEZE", "REPAIRED", "REPO_SCALEUP"):
        target = getattr(module, name)
        if not target.exists():
            raise SystemExit(f"rebound input does not exist: {name} -> {target}")
    return module


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--tag", default="release")
    parser.add_argument("--data", default=str(REPO / "data"))
    parser.add_argument("--n-permutations", type=int, default=None)
    args = parser.parse_args(argv)

    module = load(pathlib.Path(args.data).resolve())
    forwarded = ["--output-dir", args.output_dir, "--tag", args.tag]
    if args.n_permutations is not None:
        forwarded += ["--n-permutations", str(args.n_permutations)]
    return int(module.main(forwarded))


if __name__ == "__main__":
    raise SystemExit(main())
