#!/usr/bin/env bash
set -euo pipefail
count=${1:-3}
[[ $count =~ ^[1-9][0-9]*$ ]] || { echo 'Expected a positive session count' >&2; exit 2; }
matlab=${MATLAB_ROOT:-/root/autodl-tmp/MATLAB/R2024b}/bin/matlab
[[ -x $matlab ]] || { echo "Not executable: $matlab" >&2; exit 1; }
command -v tmux >/dev/null
for ((index=1; index<=count; index++)); do
  name=Heli$index
  if tmux has-session -t "=$name" 2>/dev/null; then
    echo "Keeping existing tmux session $name; check its shared name manually."
  else
    tmux new-session -d -s "$name" "$matlab" -licmode online -nodisplay -r "matlab.engine.shareEngine('$name'); disp(matlab.engine.engineName)"
  fi
  echo "tmux attach -t =$name"
done
