#!/usr/bin/env python3
"""Prepare a speaker-disjoint Hindi DEV manifest from Common Voice 28.0.

This wrapper uses only train.tsv, dev.tsv and other.tsv through the existing
privacy-preserving preparation helper. It never reads test.tsv. Raw client IDs
are used only as opaque grouping values and immediately converted to HMACs;
the script never attempts to identify a contributor or export an identifier.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from prepare_common_voice28 import prepare, write_jsonl

DATASET_ID = "cmxnvf0jj00a107o0f9rcrwis"
DATASET_REVISION = "cv-corpus-28.0-2026-12-04"
DATASET_URL = f"https://mozilladatacollective.com/datasets/{DATASET_ID}"
DATASET_LICENSE = "CC0-1.0"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-root", type=Path, required=True,
                        help="Extracted Hindi archive folder containing train.tsv, dev.tsv, other.tsv and clips/.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hmac-key-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    parser.add_argument("--dev-percent", type=float, default=10.0,
                        help="Additional publisher-TRAIN speaker percentage to reserve in DEV.")
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--min-upvotes", type=int, default=1)
    parser.add_argument("--max-downvotes", type=int, default=0)
    args = parser.parse_args()

    secret = os.environ.get(args.hmac_key_env, "")
    if len(secret.encode("utf-8")) < 32:
        raise SystemExit(
            f"Environment variable {args.hmac_key_env} must contain at least "
            "32 UTF-8 bytes; never put the key in a file, GitHub, or a command line."
        )

    manifest, stats = prepare(
        corpus_root=args.corpus_root,
        language="Hindi",
        locale="hi",
        dataset_id=DATASET_ID,
        dataset_revision=DATASET_REVISION,
        license_source=DATASET_URL,
        hmac_key=secret.encode("utf-8"),
        dev_percent=args.dev_percent,
        seed=args.seed,
        min_upvotes=args.min_upvotes,
        max_downvotes=args.max_downvotes,
    )
    # The canonical manifest contains TRAIN and speaker-held-out DEV only.
    # It has no TEST records, raw client IDs, or unlabelled sentence targets.
    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "canonical_manifest.jsonl"
    inventory_path = out / "inventory.json"
    if manifest_path.exists() or inventory_path.exists():
        raise FileExistsError("Refusing to overwrite an existing Common Voice preparation output.")
    write_jsonl(manifest_path, manifest)
    inventory_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": stats["status"],
        "dataset_id": stats["dataset_id"],
        "dataset_revision": stats["dataset_revision"],
        "train_rows": stats["train_rows"],
        "dev_rows": stats["dev_rows"],
        "train_speakers": stats["train_speakers"],
        "dev_speakers": stats["dev_speakers"],
        "train_dev_speaker_overlap": stats["train_dev_speaker_overlap"],
        "test_tsv_opened": stats["test_tsv_opened"],
        "raw_client_ids_exported": stats["raw_client_ids_exported"],
        "canonical_manifest": str(manifest_path),
        "inventory": str(inventory_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
