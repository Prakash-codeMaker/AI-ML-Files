#!/usr/bin/env python3
"""Private, bounded extractor for Mozilla Common Voice Scripted Speech 28.0.

Uses only Mozilla Data Collective's authenticated API or an archive the user
has already downloaded through that API. Reads only the locale's train.tsv,
which is already drawn from the validated, speaker-disjoint source TRAIN split.
Never reads source DEV/TEST or demographic columns. MP3 is decoded to mono
16 kHz PCM with ffmpeg. Outputs remain local and must not be re-hosted/shared.

The API key is read only from MDC_API_KEY. Speaker salt is read only from
COMMON_VOICE_SPEAKER_HMAC_SALT. Neither secret is printed or written to disk.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import unicodedata
import wave

import requests

API_BASE = "https://mozilladatacollective.com/api"
RELEASE = "cv-corpus-28.0-2026-12-04"
DATASETS = {
    "as": {
        "dataset_id": "cmxnuhwcn006w07o0jhw371t0",
        "name": "Assamese",
        "published_bytes": 161_980_000,
    },
    "bn": {
        "dataset_id": "cmxnx10l300fv07o00x3agpve",
        "name": "Bengali",
        "published_bytes": 24_860_000_000,
    },
    "or": {
        "dataset_id": "cmxnvg4oh00a707o0x782atby",
        "name": "Odia",
        "published_bytes": 794_500_000,
    },
}
REQUIRED_COLUMNS = ("client_id", "path", "sentence")
FORBIDDEN_OUTPUT_KEYS = {
    "client_id", "age", "gender", "accents", "accent", "variant",
    "sentence_domain", "raw_speaker_id",
}


def _hmac_hex(salt: str, purpose: str, value: str) -> str:
    message = (purpose + "\0" + value).encode("utf-8")
    return hmac.new(salt.encode("utf-8"), message, hashlib.sha256).hexdigest()


def speaker_group(salt: str, client_id: str) -> str:
    # The prefix is intentionally common across locales so cross-language
    # appearances of the same Common Voice contributor share one group.
    return _hmac_hex(salt, "common-voice-28-speaker", client_id)


def speaker_partition(salt: str, client_id: str, dev_permille: int) -> str:
    bucket = int(_hmac_hex(salt, "common-voice-28-split", client_id)[:8], 16) % 1000
    return "dev" if bucket < dev_permille else "train"


def _safe_clip_name(raw: str) -> str:
    path = PurePosixPath(str(raw or ""))
    if path.is_absolute() or len(path.parts) != 1 or path.name in {"", ".", ".."}:
        raise ValueError("unsafe Common Voice clip path")
    if not re.fullmatch(r"[A-Za-z0-9._-]+\.mp3", path.name, flags=re.IGNORECASE):
        raise ValueError("unexpected Common Voice clip filename")
    return path.name


def _find_train_tsv_and_rows(
    archive_path: Path, language: str, *, limit: int, salt: str, dev_permille: int
) -> tuple[str, list[dict]]:
    """Stream to train.tsv, retaining only bounded metadata needed for selection."""
    candidates = []
    seen_clip_names = set()
    found = False
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) < 2:
                continue
            if parts[-2:] != (language, "train.tsv"):
                continue
            if found:
                raise ValueError("archive contains more than one matching train.tsv")
            found = True
            tsv_stream = archive.extractfile(member)
            if tsv_stream is None:
                raise ValueError("could not read Common Voice train.tsv")
            # TarFile's streaming ExFileObject wraps a non-seekable _Stream.
            # Read only the small TRAIN TSV member into memory, then parse via
            # StringIO; the archive audio remains streamed and is never bulk-extracted.
            tsv_bytes = tsv_stream.read()
            with io.StringIO(tsv_bytes.decode("utf-8-sig")) as text_stream:
                reader = csv.DictReader(text_stream, delimiter="\t")
                headers = set(reader.fieldnames or [])
                missing = [key for key in REQUIRED_COLUMNS if key not in headers]
                if missing:
                    raise ValueError("train.tsv is missing required columns: " + ", ".join(missing))
                for row in reader:
                    client_id = str(row.get("client_id") or "").strip()
                    sentence = unicodedata.normalize("NFC", str(row.get("sentence") or "")).strip()
                    try:
                        clip_name = _safe_clip_name(row.get("path", ""))
                    except ValueError:
                        continue
                    if not client_id or not sentence:
                        continue
                    if clip_name in seen_clip_names:
                        continue
                    seen_clip_names.add(clip_name)
                    selection_key = _hmac_hex(
                        salt, "common-voice-28-selection",
                        language + "\0" + client_id + "\0" + clip_name,
                    )
                    candidates.append({
                        "archive_member": str(PurePosixPath(*parts[:-1]) / "clips" / clip_name),
                        "clip_name": clip_name,
                        "text": sentence,
                        "speaker_group_hmac": speaker_group(salt, client_id),
                        "internal_split": speaker_partition(salt, client_id, dev_permille),
                        "selection_key": selection_key,
                    })
            parent = str(PurePosixPath(member.name).parent)
            break

    if not found:
        raise ValueError(f"archive does not contain a locale-specific {language}/train.tsv")
    chosen = sorted(candidates, key=lambda item: item["selection_key"])[:limit]
    for item in chosen:
        item.pop("selection_key", None)
    return parent, chosen


def decode_mp3_to_wav(mp3_bytes: bytes, *, ffmpeg_bin: str = "ffmpeg") -> bytes:
    """Decode a single MP3 clip to mono 16 kHz PCM WAV without temp files."""
    executable = shutil.which(ffmpeg_bin)
    if executable is None:
        raise RuntimeError("ffmpeg is required; install it before extraction")
    process = subprocess.run(
        [
            executable, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-map", "0:a:0", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", "-f", "wav", "pipe:1",
        ],
        input=mp3_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=90,
        check=False,
    )
    if process.returncode != 0 or not process.stdout:
        raise ValueError("ffmpeg could not decode a selected MP3 clip")
    return process.stdout


def _wav_duration(wav_bytes: bytes) -> float:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        if wav_file.getnchannels() != 1 or wav_file.getframerate() != 16000:
            raise ValueError("decoded audio is not mono 16 kHz PCM")
        if wav_file.getsampwidth() != 2 or wav_file.getcomptype() != "NONE":
            raise ValueError("decoded audio is not signed 16-bit PCM")
        frames = wav_file.getnframes()
        if frames <= 0:
            raise ValueError("decoded audio is empty")
        return frames / 16000.0


def _private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass


def _write_private(path: Path, payload: bytes) -> None:
    _private_dir(path.parent)
    path.write_bytes(payload)
    try:
        path.chmod(0o600)
    except OSError:
        pass


def extract_archive(
    archive_path: Path,
    language: str,
    output_root: Path,
    *,
    max_clips: int,
    salt: str,
    dev_permille: int,
    seen_audio_hashes: set[str],
) -> dict:
    if language not in DATASETS:
        raise ValueError(f"unsupported language: {language}")
    if max_clips < 1:
        raise ValueError("max_clips must be positive")
    if not 1 <= dev_permille <= 500:
        raise ValueError("dev_permille must be between 1 and 500")
    archive_path = archive_path.expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)

    _, selected = _find_train_tsv_and_rows(
        archive_path, language, limit=max_clips, salt=salt, dev_permille=dev_permille
    )
    wanted = {item["archive_member"]: item for item in selected}
    counts = {"train": 0, "dev": 0}
    excluded = {"missing_audio": 0, "decode_or_audio_invalid": 0, "duplicate_audio": 0}
    manifest_rows = {"train": [], "dev": []}
    audio_root = output_root / "audio" / language
    _private_dir(audio_root)

    # Second bounded streaming pass extracts only the selected TRAIN clips.
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            row = wanted.pop(member.name, None)
            if row is None:
                continue
            if not member.isfile():
                excluded["missing_audio"] += 1
                continue
            mp3_stream = archive.extractfile(member)
            if mp3_stream is None:
                excluded["missing_audio"] += 1
                continue
            try:
                mp3_bytes = mp3_stream.read()
                wav_bytes = decode_mp3_to_wav(mp3_bytes)
                duration = _wav_duration(wav_bytes)
                if not 0.2 <= duration <= 30.0:
                    raise ValueError("clip duration outside 0.2–30 second bounds")
            except Exception:
                excluded["decode_or_audio_invalid"] += 1
                continue

            digest = hashlib.sha256(wav_bytes).hexdigest()
            if digest in seen_audio_hashes:
                excluded["duplicate_audio"] += 1
                continue
            seen_audio_hashes.add(digest)
            destination = audio_root / f"{language}_{digest[:24]}.wav"
            _write_private(destination, wav_bytes)
            split = row["internal_split"]
            manifest_rows[split].append({
                "audio_filepath": str(destination.resolve()),
                "duration": round(duration, 6),
                "lang": language,
                "audio_sha256": digest,
                "text": row["text"],
                "source_dataset_id": DATASETS[language]["dataset_id"],
                "source_release": RELEASE,
                "source_license": "CC0-1.0",
                "source_split": "train",
                "speaker_group_hmac": row["speaker_group_hmac"],
                "split": split,
            })
            counts[split] += 1
            if not wanted:
                break

    excluded["missing_audio"] += len(wanted)
    if counts["train"] + counts["dev"] == 0:
        raise RuntimeError(f"no usable clips were extracted for language {language}")
    return {
        "language": language,
        "dataset_id": DATASETS[language]["dataset_id"],
        "selected_train_rows": len(selected),
        "extracted_train": counts["train"],
        "extracted_dev": counts["dev"],
        "excluded": excluded,
        "manifest_rows": manifest_rows,
        "archive_sha256": _sha256_file(archive_path),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def request_download_url(dataset_id: str, api_key: str) -> dict:
    if not api_key.strip():
        raise RuntimeError("MDC_API_KEY is not set; create an API key in Mozilla Data Collective")
    try:
        response = requests.post(
            f"{API_BASE}/datasets/{dataset_id}/download",
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
            timeout=(10, 60),
        )
    except requests.RequestException as exc:
        raise RuntimeError("Mozilla Data Collective download request failed before a response") from None

    if response.status_code == 401:
        raise RuntimeError("MDC rejected the API key (HTTP 401)")
    if response.status_code == 403:
        raise RuntimeError(
            "MDC access is not approved (HTTP 403): complete your profile and accept this dataset's terms in the web UI"
        )
    if response.status_code == 429:
        raise RuntimeError("MDC download quota/rate limit reached (HTTP 429)")
    if response.status_code != 200:
        raise RuntimeError(f"MDC download request returned HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("MDC returned a non-JSON download response") from exc
    if not isinstance(payload, dict) or not payload.get("downloadUrl") or not payload.get("sizeBytes"):
        raise RuntimeError("MDC download response is missing downloadUrl or sizeBytes")
    if not str(payload["downloadUrl"]).startswith("https://"):
        raise RuntimeError("MDC returned a non-HTTPS download URL")
    return payload


def download_archive(
    language: str, cache_root: Path, *, api_key: str, max_download_gb: float
) -> Path:
    meta = DATASETS[language]
    max_bytes = int(max_download_gb * 1024 ** 3)
    # Refuse oversized published archives before making an API download request.
    if int(meta["published_bytes"]) > max_bytes:
        raise RuntimeError(
            f"{language} archive is approximately {meta['published_bytes'] / 1024**3:.2f} GiB; "
            f"configured limit is {max_download_gb:.2f} GiB. Increase --max-download-gb explicitly to proceed."
        )
    payload = request_download_url(meta["dataset_id"], api_key)
    try:
        expected_bytes = int(payload["sizeBytes"])
    except (TypeError, ValueError) as exc:
        raise RuntimeError("MDC returned an invalid archive size") from exc
    if expected_bytes <= 0 or expected_bytes > max_bytes:
        raise RuntimeError(
            f"{language} archive is {expected_bytes / 1024**3:.2f} GiB; "
            f"configured limit is {max_download_gb:.2f} GiB. Increase --max-download-gb explicitly to proceed."
        )

    cache_root = cache_root.expanduser().resolve()
    _private_dir(cache_root)
    destination = cache_root / f"common-voice-28-{language}-{meta['dataset_id']}.tar.gz"
    partial = destination.with_suffix(destination.suffix + ".partial")
    if destination.exists():
        if destination.stat().st_size != expected_bytes:
            raise RuntimeError("existing cached archive has the wrong size; remove it explicitly before retrying")
        return destination

    try:
        with requests.get(str(payload["downloadUrl"]), stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            written = 0
            with partial.open("wb") as out:
                try:
                    partial.chmod(0o600)
                except OSError:
                    pass
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > expected_bytes or written > max_bytes:
                        raise RuntimeError("download exceeded the size announced by MDC")
                    out.write(chunk)
    except requests.RequestException as exc:
        raise RuntimeError("archive transfer failed; remove the partial file before retrying") from None
    except Exception:
        # Keep no incomplete or unverified archive that could be mistaken for a source.
        partial.unlink(missing_ok=True)
        raise

    if not partial.exists() or partial.stat().st_size != expected_bytes:
        partial.unlink(missing_ok=True)
        raise RuntimeError("downloaded archive size differs from the MDC response")

    checksum = str(payload.get("checksum") or "").strip().lower()
    if checksum.startswith("sha256:"):
        checksum = checksum.split(":", 1)[1]
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        partial.unlink(missing_ok=True)
        raise RuntimeError("MDC response did not provide a usable SHA-256 checksum")
    actual = _sha256_file(partial)
    if not hmac.compare_digest(actual, checksum):
        partial.unlink(missing_ok=True)
        raise RuntimeError("downloaded archive SHA-256 does not match MDC")
    partial.replace(destination)
    return destination


def _write_manifests(output_root: Path, results: list[dict]) -> dict:
    manifest_root = output_root / "manifests"
    _private_dir(manifest_root)
    global_counts = {"train": 0, "dev": 0}
    for split in ("train", "dev"):
        path = manifest_root / f"common_voice_28_{split}.jsonl"
        temp_path = path.with_suffix(".jsonl.tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            for result in results:
                for row in result["manifest_rows"][split]:
                    forbidden = FORBIDDEN_OUTPUT_KEYS.intersection(row)
                    if forbidden:
                        raise AssertionError(f"privacy contract violation: {sorted(forbidden)}")
                    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    global_counts[split] += 1
        try:
            temp_path.chmod(0o600)
        except OSError:
            pass
        temp_path.replace(path)
    report = {
        "dataset_family": "Mozilla Common Voice Scripted Speech 28.0",
        "release": RELEASE,
        "license": "CC0-1.0",
        "languages": {},
        "counts": global_counts,
        "raw_audio_and_manifests_are_local_only": True,
        "raw_client_ids_or_demographics_persisted": False,
        "source_dev_or_test_read": False,
        "speaker_identification_or_voice_cloning_performed": False,
        "dataset_rehosting_or_redistribution_performed": False,
    }
    for result in results:
        report["languages"][result["language"]] = {
            key: value for key, value in result.items() if key != "manifest_rows"
        }
    report_path = output_root / "extraction_report.json"
    _write_private(report_path, (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode())
    return report


def self_test() -> None:
    import unittest
    from unittest.mock import patch

    def fake_wav(duration=1.0):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16000)
            output.writeframes(b"\0\0" * int(16000 * duration))
        return buffer.getvalue()

    class CommonVoiceExtractorTests(unittest.TestCase):
        def test_speaker_split_is_stable_and_cross_language_keyed(self):
            salt = "synthetic-secret-0123456789"
            self.assertEqual(speaker_group(salt, "speaker-a"), speaker_group(salt, "speaker-a"))
            self.assertNotEqual(speaker_group(salt, "speaker-a"), speaker_group(salt, "speaker-b"))
            self.assertIn(speaker_partition(salt, "speaker-a", 100), {"train", "dev"})

        def test_rejects_path_traversal(self):
            with self.assertRaises(ValueError):
                _safe_clip_name("../outside.mp3")

        def test_extracts_only_selected_train_rows_and_strips_demographics(self):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                archive_path = root / "cv-as.tar.gz"
                tsv = (
                    "client_id\tpath\tsentence\tage\tgender\taccents\n"
                    "speaker-a\tone.mp3\tঅসমীয়া ভাষা\tthirties\tmale\taccent-a\n"
                    "speaker-a\ttwo.mp3\tমই ভাল আছোঁ\ttwenties\tmale\taccent-a\n"
                    "speaker-b\tthree.mp3\tএয়া পৰীক্ষা\t\t\t\n"
                ).encode("utf-8")
                with tarfile.open(archive_path, "w:gz") as archive:
                    tsv_info = tarfile.TarInfo("cv-corpus-28.0-2026-12-04/as/train.tsv")
                    tsv_info.size = len(tsv)
                    archive.addfile(tsv_info, io.BytesIO(tsv))
                    for name in ("one.mp3", "two.mp3", "three.mp3"):
                        data = b"synthetic-mp3"
                        info = tarfile.TarInfo(
                            "cv-corpus-28.0-2026-12-04/as/clips/" + name
                        )
                        info.size = len(data)
                        archive.addfile(info, io.BytesIO(data))
                salt = "synthetic-secret-0123456789"
                with patch(
                    __name__ + ".decode_mp3_to_wav",
                    side_effect=[fake_wav(1.0), fake_wav(1.1), fake_wav(1.2)],
                ):
                    result = extract_archive(
                        archive_path, "as", root / "out", max_clips=10, salt=salt,
                        dev_permille=500, seen_audio_hashes=set(),
                    )
                self.assertEqual(result["selected_train_rows"], 3)
                self.assertEqual(
                    result["extracted_train"] + result["extracted_dev"], 3
                )
                rows = result["manifest_rows"]["train"] + result["manifest_rows"]["dev"]
                self.assertEqual(len(rows), 3)
                for row in rows:
                    self.assertFalse(FORBIDDEN_OUTPUT_KEYS.intersection(row))
                    self.assertNotIn("speaker-a", json.dumps(row))
                a_rows = [row for row in rows if row["speaker_group_hmac"] == speaker_group(salt, "speaker-a")]
                self.assertEqual(len(a_rows), 2)
                self.assertEqual(a_rows[0]["split"], a_rows[1]["split"])
                self.assertTrue(all(Path(row["audio_filepath"]).is_file() for row in rows))

        def test_deduplicates_audio_globally(self):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                archive_path = root / "cv-as.tar.gz"
                tsv = (
                    "client_id\tpath\tsentence\n"
                    "speaker-a\tone.mp3\tঅসমীয়া ভাষা\n"
                    "speaker-b\ttwo.mp3\tমই ভাল আছোঁ\n"
                ).encode("utf-8")
                with tarfile.open(archive_path, "w:gz") as archive:
                    info = tarfile.TarInfo("corpus/as/train.tsv")
                    info.size = len(tsv)
                    archive.addfile(info, io.BytesIO(tsv))
                    for name in ("one.mp3", "two.mp3"):
                        data = b"fake"
                        info = tarfile.TarInfo("corpus/as/clips/" + name)
                        info.size = len(data)
                        archive.addfile(info, io.BytesIO(data))
                shared = fake_wav(1.0)
                with patch(__name__ + ".decode_mp3_to_wav", return_value=shared):
                    seen = set()
                    result = extract_archive(
                        archive_path, "as", root / "out", max_clips=10,
                        salt="synthetic-secret-0123456789", dev_permille=100,
                        seen_audio_hashes=seen,
                    )
                self.assertEqual(
                    result["extracted_train"] + result["extracted_dev"], 1
                )
                self.assertEqual(result["excluded"]["duplicate_audio"], 1)

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CommonVoiceExtractorTests)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", default="as,or", help="comma-separated locales; default avoids the 24.86 GB Bengali archive")
    parser.add_argument("--archive", action="append", default=[], metavar="LANG=PATH", help="use a previously downloaded MDC archive; repeat per locale")
    parser.add_argument("--download", action="store_true", help="request and immediately extract archives from the authenticated Mozilla Data Collective API")
    parser.add_argument("--download-only", action="store_true", help="download authorized archives to the private cache without extracting; combine them in one later --archive run")
    parser.add_argument("--cache-root", type=Path, default=Path("./private_data/common_voice_28_archives"))
    parser.add_argument("--output-root", type=Path, default=Path("./private_data/common_voice_28_extracted"))
    parser.add_argument("--max-clips-per-language", type=int, default=1000)
    parser.add_argument("--max-download-gb", type=float, default=2.0)
    parser.add_argument("--dev-permille", type=int, default=100, help="speaker-group share for internal dev; default 100 = 10%%")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    if args.max_clips_per_language < 1 or args.max_download_gb <= 0:
        parser.error("clip cap and download limit must be positive")
    salt = os.environ.get("COMMON_VOICE_SPEAKER_HMAC_SALT", "")
    if len(salt) < 24:
        parser.error("set COMMON_VOICE_SPEAKER_HMAC_SALT to a random private secret of at least 24 characters")
    languages = [item.strip() for item in args.languages.split(",") if item.strip()]
    if not languages or len(set(languages)) != len(languages) or any(item not in DATASETS for item in languages):
        parser.error("--languages must be a unique comma-separated subset of as,bn,or")
    archives = {}
    for raw in args.archive:
        if "=" not in raw:
            parser.error("--archive must use LANG=PATH")
        language, filename = raw.split("=", 1)
        if language not in DATASETS or language in archives:
            parser.error("each --archive must specify one unique locale: as, bn or or")
        archives[language] = Path(filename)
    if archives and args.download:
        parser.error("use either local --archive inputs or --download, not both")
    if archives:
        if set(archives) != set(languages):
            parser.error("--languages must match the locale codes supplied with --archive")
    elif args.download:
        api_key = os.environ.get("MDC_API_KEY", "")
        if not api_key:
            parser.error("set MDC_API_KEY privately after accepting each dataset's terms in the Mozilla Data Collective web UI")
        for language in languages:
            archives[language] = download_archive(
                language, args.cache_root, api_key=api_key,
                max_download_gb=args.max_download_gb,
            )
    else:
        parser.error("supply --archive LANG=PATH or --download")

    output_root = args.output_root.expanduser().resolve()
    existing_manifests = [
        output_root / "manifests" / "common_voice_28_train.jsonl",
        output_root / "manifests" / "common_voice_28_dev.jsonl",
    ]
    if any(path.exists() for path in existing_manifests):
        parser.error("output root already has Common Voice manifests; choose a fresh output-root rather than overwrite or merge corpora implicitly")
    _private_dir(output_root)
    seen_audio_hashes: set[str] = set()
    results = []
    for language in languages:
        print(json.dumps({"stage": "extract", "language": language, "selected_cap": args.max_clips_per_language}))
        results.append(extract_archive(
            archives[language], language, output_root,
            max_clips=args.max_clips_per_language,
            salt=salt, dev_permille=args.dev_permille,
            seen_audio_hashes=seen_audio_hashes,
        ))
    report = _write_manifests(output_root, results)
    print(json.dumps({
        "status": "completed",
        "counts": report["counts"],
        "languages": {
            lang: {
                "selected_train_rows": row["selected_train_rows"],
                "extracted_train": row["extracted_train"],
                "extracted_dev": row["extracted_dev"],
                "excluded": row["excluded"],
            }
            for lang, row in report["languages"].items()
        },
        "raw_client_ids_or_demographics_persisted": False,
        "source_dev_or_test_read": False,
        "manifests_and_audio_local_only": True,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
