#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

echo
echo "SOVEREIGN CPU ASR - PHYSICAL DEVICE CHECK"
echo "This test runs locally. Audio is not uploaded; the transcript is not shown or saved."
echo "Use a clear 10-60 second speech recording."
echo
read -r -p "Audio file path: " audio
if [[ ! -f "$audio" ]]; then
  echo "ERROR: audio file not found: $audio" >&2
  exit 1
fi
read -r -p "Language code (as/bn/gu/hi/mr/or/pa): " language
python3 verify_install.py --audio "$audio" --language "$language" --threads 2 --beam 1
