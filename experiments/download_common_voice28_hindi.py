#!/usr/bin/env python3
"""Download Common Voice 28 Hindi through the official Mozilla Data Collective SDK.

Requires the account holder to have accepted the dataset terms on Mozilla Data
Collective and to provide MDC_API_KEY in the local environment. The key is never
accepted on the command line, written to disk, or printed.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

DATASET_ID = "cmxnvf0jj00a107o0f9rcrwis"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if not os.environ.get("MDC_API_KEY", "").strip():
        raise SystemExit(
            "MDC_API_KEY is missing. Create your own Mozilla Data Collective API "
            "credential after reviewing/accepting the dataset terms, then set "
            "MDC_API_KEY in your local shell. Do not paste it into chat or commit it."
        )
    try:
        from datacollective import download_dataset
    except ImportError as exc:
        raise SystemExit(
            'Install the official Mozilla SDK first: python -m pip install "datacollective>=0.2.0"'
        ) from exc

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    result = download_dataset(
        DATASET_ID,
        download_directory=str(out_dir),
        show_progress=True,
        extract=True,
    )
    print(f"Downloaded/extracted Common Voice 28 Hindi to: {Path(result).resolve()}")
    print("Keep the archive and extracted corpus local; do not re-host or re-share it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
