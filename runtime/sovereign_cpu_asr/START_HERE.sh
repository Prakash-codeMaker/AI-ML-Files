#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

echo "SOVEREIGN CPU ASR - Linux x86_64"
echo "Offline speech recognition: seven Scheduled Indian languages"
echo

if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: install Python 3.10 or newer."
  exit 1
fi
python3 -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: FFmpeg is missing. Ubuntu/Debian: sudo apt-get install ffmpeg"
  exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
  echo "Creating local Python environment..."
  python3 -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.txt

echo
echo "Language codes: as=Assamese, bn=Bengali, gu=Gujarati, hi=Hindi, mr=Marathi, or=Odia, pa=Punjabi"
read -r -p "Audio file path: " audio
read -r -p "Language code (as/bn/gu/hi/mr/or/pa): " language
if [[ ! -f "$audio" ]]; then
  echo "ERROR: audio file not found: $audio"
  exit 1
fi
case "$language" in as|bn|gu|hi|mr|or|pa) ;; *) echo "ERROR: unsupported language code"; exit 1;; esac

exec .venv/bin/python run_sov_cpu_asr.py --audio "$audio" --language "$language" --threads 2 --beam 4
