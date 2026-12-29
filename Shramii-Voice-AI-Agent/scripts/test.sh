#!/usr/bin/env bash
set -euo pipefail
python -m py_compile app/*.py tests/*.py
python -m pytest -q
python -m app.demo
