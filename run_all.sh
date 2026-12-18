#!/usr/bin/env bash
# Run every lesson in order, pausing between them. Usage: ./run_all.sh [--no-pause]
cd "$(dirname "$0")"; [ -d .venv ] && . .venv/bin/activate
for f in lessons/*.py; do
  echo; echo "################  $f  ################"
  python "$f" || { echo "FAILED: $f"; exit 1; }
  [ "$1" = "--no-pause" ] || read -rp $'\n[enter for next lesson] '
done
