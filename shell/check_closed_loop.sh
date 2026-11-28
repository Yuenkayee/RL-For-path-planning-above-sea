#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON_BIN:-python3}
if [[ ${1:-} == --install ]]; then
  shift
  if [[ -n ${MPM_BIN:-} ]]; then
    : "${MATLAB_ROOT:?Set MATLAB_ROOT to the licensed MATLAB installation directory}"
    "$MPM_BIN" install --release="${MATLAB_RELEASE:-R2024b}" --destination="$MATLAB_ROOT" --products MATLAB Simulink Control_System_Toolbox Robust_Control_Toolbox
    export MATLAB_BIN="$MATLAB_ROOT/bin/matlab"
  fi
  deps=$("$PY" -c 'import tomllib; print("\n".join(tomllib.load(open("pyproject.toml","rb"))["project"]["dependencies"]))')
  while IFS= read -r requirement; do requirements+=("$requirement"); done <<< "$deps"
  "$PY" -m pip install "${requirements[@]}"
fi
exec "$PY" scripts/closed_loop_test.py check "$@"
