#!/usr/bin/env bash
# Reproduce every load-bearing number in the manuscript, or fail closed.
#
# Default mode runs the full path: environment check, banked-input SHA-256
# verification, producer-identity check, two runs of each deterministic
# producer, comparison of all 173 frozen values, and a leaf-by-leaf cross-check
# against the sealed CANON producer outputs. Nothing is simulated and nothing
# outside the scratch directory and results/reproduce/ is written.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${HERE}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
# One numerical core per process keeps the linear algebra deterministic.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

PYTHON="${PYTHON:-python3}"

usage() {
  cat <<'EOF'
Usage: ./reproduce.sh [values|audit|all|quick] [scratch-directory]

  values  Reproduce the 173 frozen load-bearing values (default).
  audit   Run the repository self-audit only.
  all     values, then audit.
  quick   Smoke mode: 200 permutation draws instead of 10000. The pooled slope
          and both panels stay exact but the permutation p value is not the
          frozen protocol, so this mode always reports NOT_A_VALID_REPRODUCTION.

The scratch directory must be empty or absent; it defaults to a fresh
mkdtemp directory. Full campaigns are never launched by this script: the
drivers under scripts/ prepare and shear independent glasses and take
core-hours. See each driver's --help.
EOF
}

mode="${1:-values}"
scratch="${2:-}"

new_scratch() {
  if [ -n "${scratch}" ]; then
    mkdir -p "${scratch}"
    printf '%s' "${scratch}"
  else
    mktemp -d "${TMPDIR:-/tmp}/codimension_reproduce.XXXXXX"
  fi
}

case "${mode}" in
  values)
    "${PYTHON}" "${HERE}/verify/reproduce_letter_values.py" --scratch "$(new_scratch)"
    ;;
  quick)
    "${PYTHON}" "${HERE}/verify/reproduce_letter_values.py" --scratch "$(new_scratch)" --quick
    ;;
  audit)
    "${PYTHON}" "${HERE}/verify/self_audit.py"
    ;;
  all)
    "${PYTHON}" "${HERE}/verify/reproduce_letter_values.py" --scratch "$(new_scratch)"
    echo
    "${PYTHON}" "${HERE}/verify/self_audit.py"
    ;;
  -h | --help | help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
