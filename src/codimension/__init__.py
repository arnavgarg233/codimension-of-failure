"""Predicting and controlling shear-band location in amorphous solids."""

import sys

if sys.version_info < (3, 11):
    raise RuntimeError(
        "codimension requires Python 3.11 or newer (developed and tested on "
        f"3.13.14); this interpreter is {sys.version_info.major}."
        f"{sys.version_info.minor}. Earlier versions lack datetime.UTC, which "
        "the artifact registry uses to stamp every result."
    )

__version__ = "0.1.0"
