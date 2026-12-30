#!/usr/bin/env python3
"""Bounded-sample access preflight for gated Hugging Face speech datasets.

Uses the Hugging Face CLI's existing local login. Samples only TRAIN and
DEV/VALID split rows, prints schema/type summaries, and never prints audio,
transcript, speaker, demographic, or location values. This is not an audio
integrity test and does not create a training manifest.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import islice
from typing import Any

TARGET_CONFIGS = ("assamese", "bengali", "hindi", "odia")
ALLOWED_SPLITS = {"train", "dev", "valid", "validation"}
TRANSCRIPT_FIELDS = {"text", "transcript", "normalized", "verbatim"}
SPEAKER_FIELDS = {"speaker_id", "speaker", "client_id", "speaker_hmac"}
AUDIO_FIELDS = {"audio", "audio_filepath", "audio_path", "path", "file"}
DURATION_FIELDS = {"duration", "duration_seconds", "audio_duration"}


def describe_value(value: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"python_type": type(value).__name__}
    if isinstance(value, dict):
        result["nested_fields"] = sorted(str(k) for k in value.keys())
        if "bytes" in value:
            result["has_audio_bytes"] = value["bytes"] is not None
        if "path" in value:
            result["has_audio_path"] = isinstance(value["path"], str) and bool(value["path"])
        if "array" in value:
            result["has_decoded_array"] = value["array"] is not None
    return result


def inspect_repo(repo_id: str, requested_configs: list[str], limit: int) -> dict[str, Any]:
    try:
        from huggingface_hub import HfApi
        from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install requirements with: pip install 'huggingface_hub>=0.25' 'datasets>=3,<5'"
        ) from exc

    api = HfApi()
    identity = api.whoami()
    if not identity:
        raise RuntimeError("No authenticated Hugging Face login was found; run hf auth login first.")

    # This call is the permission check. A gated-access denial will fail here.
    info = api.dataset_info(repo_id=repo_id, files_metadata=True, token=True)
    revision = str(getattr(info, "sha", "") or "")
    if len(revision) != 40:
        raise RuntimeError(f"{repo_id}: Hub did not return a full immutable 40-character revision.")

    configs = get_dataset_config_names(repo_id, revision=revision, token=True)
    wanted = requested_configs or list(TARGET_CONFIGS)
    result: dict[str, Any] = {
        "repo_id": repo_id,
        "revision": revision,
        "authenticated_hf_user": identity.get("name") or identity.get("fullname") or "authenticated",
        "repo_file_count": len(info.siblings or []),
        "archive_or_audio_files": [
            x.rfilename for x in (info.siblings or [])
            if str(x.rfilename).lower().endswith(
                (".tar", ".tar.gz", ".tgz", ".zip", ".wav", ".flac", ".mp3", ".parquet")
            )
        ][:100],
        "configs_available": configs,
        "configs": {},
        "test_split_accessed": False,
        "content_values_printed": False,
        "bounded_sample_only": True,
        "audio_decoding_performed": False,
    }

    missing_configs = [c for c in wanted if c not in configs]
    result["missing_requested_configs"] = missing_configs

    for config in wanted:
        if config not in configs:
            continue
        splits = get_dataset_split_names(repo_id, config_name=config, revision=revision, token=True)
        config_result: dict[str, Any] = {"splits_available": splits, "sampled": {}}
        for split in splits:
            split_lower = str(split).lower()
            if split_lower not in ALLOWED_SPLITS:
                continue
            stream = load_dataset(
                repo_id, name=config, split=split,
                revision=revision, streaming=True, token=True,
            )
            rows = list(islice(iter(stream), limit))
            key_counts: Counter[str] = Counter()
            field_types: dict[str, dict[str, Any]] = {}
            for row in rows:
                for key, value in row.items():
                    key_str = str(key)
                    key_counts[key_str] += 1
                    if key_str not in field_types:
                        field_types[key_str] = describe_value(value)
            field_names = set(key_counts)
            duration_names = sorted(field_names & DURATION_FIELDS)
            audio_names = sorted(field_names & AUDIO_FIELDS)
            transcript_names = sorted(field_names & TRANSCRIPT_FIELDS)
            speaker_names = sorted(field_names & SPEAKER_FIELDS)
            config_result["sampled"][split] = {
                "rows_sampled": len(rows),
                "field_names": sorted(field_names),
                "audio_candidate_fields": audio_names,
                "transcript_candidate_fields": transcript_names,
                "speaker_candidate_fields": speaker_names,
                "duration_candidate_fields": duration_names,
                "field_types": field_types,
                "sample_contains_nonempty_transcript_candidate": any(
                    key in row and bool(str(row.get(key) or "").strip())
                    for row in rows for key in transcript_names
                ),
                "sample_contains_speaker_candidate": bool(speaker_names),
            }
        result["configs"][config] = config_result
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id", action="append", dest="repo_ids",
        help="Hugging Face dataset repo ID; repeat for multiple repositories",
    )
    parser.add_argument("--config", action="append", dest="configs",
                        help="Exact config name; repeat. Defaults to four target languages.")
    parser.add_argument("--limit", type=int, default=5,
                        help="Rows to inspect per TRAIN/DEV split (1-20; default 5).")
    args = parser.parse_args()
    if not 1 <= args.limit <= 20:
        parser.error("--limit must be between 1 and 20")
    repos = args.repo_ids or [
        "ai4bharat/IndicVoices",
        "ARTPARK-IISc/Vaani-transcription-part",
        "ai4bharat/Kathbath",
        "psdn-ai/numo-indic-speech",
    ]
    results = []
    failures = []
    for repo_id in repos:
        try:
            results.append(inspect_repo(repo_id, args.configs or [], args.limit))
        except Exception as exc:
            failures.append({"repo_id": repo_id, "error_type": type(exc).__name__, "message": str(exc)})
    output = {"results": results, "failures": failures}
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
