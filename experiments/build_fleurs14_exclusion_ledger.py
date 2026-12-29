#!/usr/bin/env python3
"""Build a hash-only FLEURS leakage-exclusion ledger from prior SOVEREIGN runs.

Downloads historical benchmark metric artifacts and streams only the exact
historical validation clips required to reconstruct prior selections (30
Odia clips plus four first-row smoke clips). It stores source-file and
decoded-waveform hashes only, never retaining or uploading audio, transcripts,
speaker IDs, or demographics.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import math
import urllib.request
import zipfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from collections import defaultdict
from pathlib import Path
from typing import Any

REPOSITORY = "Prakash-codeMaker/AI-ML-Files"
DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
EXPECTED_LANGS = {"as", "bn", "hi", "or", "kn", "ml", "mr", "pa", "ta", "te", "gu", "ne", "sd", "ur"}

# These artifacts contain prediction rows with source audio SHA-256 fields.
VALIDATION_ARTIFACTS = (
    {"workflow_run": 52466906772, "artifact_id": 18123245169, "name": "four-language early validation screen"},
    {"workflow_run": 52516353699, "artifact_id": 18142783056, "name": "four-language CTC/RNNT comparison"},
    {"workflow_run": 52518861536, "artifact_id": 18143543024, "name": "four-language Q8_0 comparison"},
    {"workflow_run": 52521663646, "artifact_id": 18146547760, "name": "four-language expanded candidate comparison"},
    {"workflow_run": 52521663646, "artifact_id": 18144178910, "name": "IndicConformer CPU comparison"},
    {"workflow_run": 52518138479, "artifact_id": 18145769175, "name": "Whisper/Omni comparison"},
    {"workflow_run": 52372733169, "artifact_id": 18084641179, "name": "eight-language CPU comparison"},
    {"workflow_run": 52515810892, "artifact_id": 18143520615, "name": "cancelled Whisper transcript-audit attempt (partial predictions)"},
    {"workflow_run": 52519216815, "artifact_id": 18144343574, "name": "100-clip-per-language SraVaani replication"},
)

PUBLISHER_TEST_ARTIFACTS = (
    {
        "workflow_run": 52453723151,
        "artifact_id": 18117346362,
        "name": "enriched OmniASR FLEURS publisher-TEST artifact",
    },
)

# FLEURS config/name aliases to the language key used in its 14-language
# materializer. Do not infer unsupported config coverage.
LANGUAGE_ALIASES = {
    "assamese": "as", "as": "as", "as_in": "as",
    "bengali": "bn", "bn": "bn", "bn_in": "bn",
    "hindi": "hi", "hi": "hi", "hi_in": "hi",
    "odia": "or", "or": "or", "or_in": "or",
    "gujarati": "gu", "gu": "gu", "gu_in": "gu",
    "kannada": "kn", "kn": "kn", "kn_in": "kn",
    "malayalam": "ml", "ml": "ml", "ml_in": "ml",
    "marathi": "mr", "mr": "mr", "mr_in": "mr",
    "nepali": "ne", "ne": "ne", "ne_np": "ne",
    "punjabi": "pa", "pa": "pa", "pa_in": "pa",
    "sindhi": "sd", "sd": "sd", "sd_in": "sd",
    "tamil": "ta", "ta": "ta", "ta_in": "ta",
    "telugu": "te", "te": "te", "te_in": "te",
    "urdu": "ur", "ur": "ur", "ur_pk": "ur",
}


def normalize_language(value: Any) -> str:
    key = str(value).strip().lower()
    if key in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[key]
    raise ValueError(f"Unsupported FLEURS language identifier in historical artifact: {value!r}")


def valid_sha256(value: Any) -> str:
    result = str(value or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", result):
        raise ValueError(f"Invalid or missing SHA-256 value: {value!r}")
    return result


def add_hash(target: dict[str, set[str]], lang: str, digest: Any) -> None:
    target[normalize_language(lang)].add(valid_sha256(digest))


def parse_validation_jsonl(
    payload: bytes,
    target: dict[str, set[str]],
) -> int:
    count = 0
    for raw_line in payload.decode("utf-8").splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        language = row.get("code") or row.get("language") or row.get("config")
        digest = row.get("audio_sha256") or row.get("source_audio_sha256")
        if language is None or digest is None:
            continue
        add_hash(target, language, digest)
        count += 1
    return count


def parse_publisher_test_json(payload: bytes, target: dict[str, set[str]]) -> int:
    document = json.loads(payload.decode("utf-8"))
    count = 0
    for row in document.get("results", []):
        language = row.get("language_config") or row.get("language_name")
        digest = row.get("source_audio_sha256")
        if language is None or digest is None:
            continue
        # e.g. "as_in" -> "as".
        add_hash(target, language, digest)
        count += 1
    return count


def download_artifact_zip(artifact_id: int, token: str) -> bytes:
    """Fetch the API redirect, then download its signed URL anonymously.

    Never forward the GitHub bearer token to the temporary artifact-storage
    host; the redirect target already carries a short-lived signature.
    """
    from urllib.error import HTTPError
    from urllib.request import HTTPRedirectHandler, build_opener

    url = f"https://api.github.com/repos/{REPOSITORY}/actions/artifacts/{artifact_id}/zip"
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "SOVEREIGN-FLEURS-exclusion-audit",
        },
    )

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = build_opener(NoRedirect())
    try:
        with opener.open(request, timeout=90) as response:
            data = response.read()
    except HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            raise
        signed_url = exc.headers.get("Location")
        if not signed_url:
            raise RuntimeError(f"Artifact {artifact_id} returned a redirect without a signed URL")
        # The second request is deliberately unauthenticated.
        with urllib.request.urlopen(
            urllib.request.Request(
                signed_url,
                headers={"User-Agent": "SOVEREIGN-FLEURS-exclusion-audit"},
            ),
            timeout=90,
        ) as response:
            data = response.read()

    if not data.startswith(b"PK"):
        raise RuntimeError(f"Artifact {artifact_id} did not return a ZIP archive")
    return data


def hashes_from_undecoded_audio(audio: dict, *, allow_resample: bool) -> set[str]:
    """Return source-file SHA when readable, plus the canonical waveform SHA.

    Streaming Audio(decode=False) rows can expose a relative archive path that
    is not a local file. In that case, use the decoded array's waveform identity
    rather than treating the relative path as a local file.
    """
    raw = audio.get("bytes")
    audio_path = audio.get("path")
    source_hash = None
    if raw is not None:
        raw = bytes(raw)
        source_hash = hashlib.sha256(raw).hexdigest()
        waveform, sample_rate = sf.read(io.BytesIO(raw), dtype="float32")
    elif audio_path and Path(str(audio_path)).is_file():
        source_hasher = hashlib.sha256()
        with Path(str(audio_path)).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                source_hasher.update(block)
        source_hash = source_hasher.hexdigest()
        waveform, sample_rate = sf.read(str(audio_path), dtype="float32")
    elif audio.get("array") is not None:
        waveform = np.asarray(audio["array"], dtype=np.float32)
        sample_rate = int(audio.get("sampling_rate", 16000))
    else:
        raise RuntimeError(
            "Historical FLEURS row has no readable source bytes/path or decoded array"
        )

    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if int(sample_rate) != 16000:
        if not allow_resample:
            raise RuntimeError(f"Historical Odia benchmark expected 16 kHz, received {sample_rate}")
        divisor = math.gcd(int(sample_rate), 16000)
        waveform = resample_poly(waveform, 16000 // divisor, int(sample_rate) // divisor)
    waveform = np.ascontiguousarray(waveform.reshape(-1), dtype=np.float32)
    if waveform.size == 0:
        raise RuntimeError("Historical FLEURS row decoded to an empty waveform")
    result = {hashlib.sha256(waveform.tobytes()).hexdigest()}
    if source_hash is not None:
        result.add(source_hash)
    return result


def reconstruct_historical_odia_validation_hashes() -> set[str]:
    """Reproduce benchmark_odia_int8.sample_odia(count=30, seed=20261228)."""
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets before rebuilding the Odia exclusion set") from exc

    config = "or_in"
    count = 30
    seed = 20261228
    dataset = load_dataset(
        DATASET_ID,
        name=config,
        split="validation",
        revision=DATASET_REVISION,
        streaming=True,
    )
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000, decode=False))
    salt = int(hashlib.sha256(config.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed + salt)
    reservoir: list[tuple[int, str]] = []
    eligible = 0

    for row_index, row in enumerate(dataset):
        reference = row.get("transcription") or row.get("raw_transcription") or ""
        if not reference:
            continue
        audio = row.get("audio")
        if not isinstance(audio, dict):
            raise RuntimeError(f"Unexpected audio payload in Odia validation row {row_index}")
        item = (row_index, audio)
        if len(reservoir) < count:
            reservoir.append(item)
        else:
            slot = rng.randrange(eligible + 1)
            if slot < count:
                reservoir[slot] = item
        eligible += 1

    if len(reservoir) != count:
        raise RuntimeError(f"Expected {count} Odia historical clips, selected {len(reservoir)}")
    # Decode/hash only the 30 selected rows; selection above uses the original
    # reservoir algorithm and consumes no audio decoding randomness.
    return {
        digest
        for _, selected_audio in reservoir
        for digest in hashes_from_undecoded_audio(selected_audio, allow_resample=False)
    }


def reconstruct_first_row_cli_integration_hashes() -> dict[str, set[str]]:
    """Reproduce test_fast_model_integration.first_audio() and hash decoded audio safely."""
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets before rebuilding the CLI integration exclusions") from exc

    configs = {"as_in": "as", "gu_in": "gu", "ur_pk": "ur", "or_in": "or"}
    result: dict[str, set[str]] = defaultdict(set)
    for config, lang in configs.items():
        dataset = load_dataset(
            DATASET_ID,
            name=config,
            split="validation",
            revision=DATASET_REVISION,
            streaming=True,
        )
        dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
        found = False
        for row in dataset:
            if not (row.get("transcription") or row.get("raw_transcription")):
                continue
            audio = row.get("audio")
            if not isinstance(audio, dict):
                continue
            try:
                hashes = hashes_from_undecoded_audio(audio, allow_resample=True)
            except RuntimeError:
                continue
            result[lang].update(hashes)
            found = True
            break
        if not found:
            raise RuntimeError(f"Could not reconstruct first eligible validation row for {config}")
    return result


def validate_required_exposure_languages(
    validation: dict[str, set[str]],
    publisher_test: dict[str, set[str]],
) -> None:
    """Fail closed unless every previously benchmarked FLEURS language has hashes."""
    required = {"as", "bn", "hi", "or"}
    missing_validation = sorted(lang for lang in required if not validation.get(lang))
    missing_test = sorted(lang for lang in required if not publisher_test.get(lang))
    if missing_validation or missing_test:
        raise RuntimeError(
            "Incomplete historical exclusions: "
            f"validation missing={missing_validation}, publisher-test missing={missing_test}"
        )


def build_ledger(token: str, *, reconstruct_odia: bool = True) -> dict:
    validation: dict[str, set[str]] = defaultdict(set)
    test: dict[str, set[str]] = defaultdict(set)
    for language in EXPECTED_LANGS:
        validation[language]
        test[language]
    validation_rows = 0
    test_rows = 0

    for item in VALIDATION_ARTIFACTS:
        archive = download_artifact_zip(item["artifact_id"], token)
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            jsonl_names = [n for n in zf.namelist() if n.endswith(".jsonl")]
            if not jsonl_names:
                continue
            for name in jsonl_names:
                validation_rows += parse_validation_jsonl(zf.read(name), validation)

    for item in PUBLISHER_TEST_ARTIFACTS:
        archive = download_artifact_zip(item["artifact_id"], token)
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            json_names = [n for n in zf.namelist() if n.endswith(".json")]
            found = False
            for name in json_names:
                try:
                    test_rows += parse_publisher_test_json(zf.read(name), test)
                    found = True
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
            if not found:
                raise RuntimeError(f"Publisher TEST metadata artifact {item['artifact_id']} contained no parseable results")

    odia_reconstruction = set()
    if reconstruct_odia:
        odia_reconstruction = reconstruct_historical_odia_validation_hashes()
        validation["or"].update(odia_reconstruction)

    first_row_cli_reconstruction = reconstruct_first_row_cli_integration_hashes()
    for language, hashes in first_row_cli_reconstruction.items():
        validation[language].update(hashes)

    # Compute global sets as well as per-language sets. A duplicate recording
    # that appears under another FLEURS configuration must also remain excluded.
    validation_hashes_global = sorted(
        {digest for values in validation.values() for digest in values}
    )
    publisher_test_hashes_global = sorted(
        {digest for values in test.values() for digest in values}
    )

    # Keep only languages actually present in the 14-config materializer.
    validation = {lang: values for lang, values in sorted(validation.items()) if lang in EXPECTED_LANGS}
    test = {lang: values for lang, values in sorted(test.items()) if lang in EXPECTED_LANGS}

    validate_required_exposure_languages(validation, test)

    return {
        "schema_version": "1.0",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license": "CC-BY-4.0",
        "purpose": "Leakage prevention for future SOVEREIGN FLEURS14 TRAIN/DEV staging. Hashes only; no audio, transcripts, speaker IDs or demographics.",
        "validation_hash_representations": [
            "Original source-file bytes SHA-256 (newer benchmark artifacts).",
            "16-kHz mono float32 decoded-waveform SHA-256 (legacy pilot artifacts).",
        ],
        "publisher_test_hash_representation": "Original source-file bytes SHA-256 from the enriched historical metadata artifact.",
        "validation_exposed_audio_hashes_global": validation_hashes_global,
        "publisher_test_exposed_audio_sha256_global": publisher_test_hashes_global,
        "validation_exposed_audio_hashes_by_language": {
            lang: sorted(values) for lang, values in validation.items()
        },
        "publisher_test_exposed_audio_sha256_by_language": {
            lang: sorted(values) for lang, values in test.items()
        },
        "source_validation_artifacts": list(VALIDATION_ARTIFACTS),
        "source_publisher_test_artifacts": list(PUBLISHER_TEST_ARTIFACTS),
        "reconstructed_unhashed_validation_exposure": {
            "workflow_run": 52371220470,
            "language": "or",
            "clips": 30,
            "hash_entries": len(odia_reconstruction),
            "selection": "exact reproduction of old Odia seeded uniform reservoir: seed=20261228, config=or_in, same eligible transcription filter; both source-file and decoded-waveform hashes stored",
        },
        "reconstructed_first_row_cli_integration_exposure": {
            "workflow_run": 52371717416,
            "language_keys": sorted(first_row_cli_reconstruction),
            "clips": len(first_row_cli_reconstruction),
            "hash_entries": sum(len(values) for values in first_row_cli_reconstruction.values()),
            "selection": "exact reproduction of old test_fast_model_integration.first_audio(): first validation row with a transcription for as_in, gu_in, ur_pk and or_in; source-file hashes are stored when locally readable and decoded-waveform hashes are always stored",
        },
        "counts": {
            "validation_metric_rows_parsed": validation_rows,
            "publisher_test_metric_rows_parsed": test_rows,
            "validation_hash_entries_total": sum(map(len, validation.values())),
            "validation_hash_entries_by_language": {
                lang: len(values) for lang, values in validation.items()
            },
            "publisher_test_hash_entries_total": sum(map(len, test.values())),
            "publisher_test_hash_entries_by_language": {
                lang: len(values) for lang, values in test.items()
            },
            "reconstructed_odia_hash_entries": len(odia_reconstruction),
            "reconstructed_first_row_cli_hash_entries": sum(
                len(values) for values in first_row_cli_reconstruction.values()
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token", default=None)
    parser.add_argument("--skip-odia-reconstruction", action="store_true")
    args = parser.parse_args()

    import os

    token = args.token or os.environ.get("GITHUB_TOKEN")
    if not token:
        raise SystemExit("Set GITHUB_TOKEN (workflow token requires actions:read)")

    ledger = build_ledger(token, reconstruct_odia=not args.skip_odia_reconstruction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Print counts only. Never print raw hashes, audio, transcripts or speaker metadata.
    print(json.dumps(ledger["counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
