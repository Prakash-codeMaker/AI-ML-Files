import csv
import hashlib
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from stage_common_voice_v28 import (
    RELEASES,
    hmac_hex,
    opaque_speaker_key,
    safe_clip_path,
    select_rows,
    split_from_speaker_key,
    stage,
)


SECRET = b"test-secret-only-do-not-use-this-for-real-datasets"


def write_release(root: Path, locale: str, rows):
    release = root / locale
    clips = release / "clips"
    clips.mkdir(parents=True)
    for row in rows:
        (clips / row["path"]).write_bytes(("synthetic-audio:" + row["path"]).encode())
    with (release / "validated.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["client_id", "path", "sentence"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)
    return release


def fake_ffmpeg(command, capture_output, text, check):
    source = Path(command[command.index("-i") + 1])
    destination = Path(command[-1])
    destination.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(source.read_bytes()).digest()
    sample = (fingerprint * 800)[:16000 * 2]
    with wave.open(str(destination), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(sample)
    return SimpleNamespace(returncode=0, stderr="")


def test_same_opaque_client_groups_across_languages_without_identity_lookup():
    as_key = opaque_speaker_key("opaque-client-token-123", SECRET)
    bn_key = opaque_speaker_key("opaque-client-token-123", SECRET)
    assert as_key == bn_key
    assert len(as_key) == 64
    assert "opaque-client-token-123" not in as_key
    assert split_from_speaker_key(as_key, SECRET) == split_from_speaker_key(bn_key, SECRET)


def test_split_is_stable_and_secret_dependent():
    speaker = opaque_speaker_key("opaque-client-a", SECRET)
    assert split_from_speaker_key(speaker, SECRET) == split_from_speaker_key(speaker, SECRET)
    other_secret = b"different-test-secret-never-use-for-production"
    other = opaque_speaker_key("opaque-client-a", other_secret)
    assert other != speaker
    assert hmac_hex(SECRET, "test", "a") != hmac_hex(SECRET, "test", "b")


def test_safe_clip_path_rejects_parent_traversal(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    try:
        safe_clip_path(clips, "../../etc/passwd")
    except ValueError:
        return
    raise AssertionError("path traversal must be rejected")


def test_safe_clip_path_rejects_symlink_escape(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    outside = tmp_path / "outside.mp3"
    outside.write_bytes(b"x")
    link = clips / "escape.mp3"
    link.symlink_to(outside)
    try:
        safe_clip_path(clips, "escape.mp3")
    except ValueError:
        return
    raise AssertionError("symlink escape must be rejected")


def test_deterministic_sampling_does_not_use_first_n_rows():
    rows = [
        {"client_id": "client-a", "path": f"{i:03}.mp3", "sentence": f"sentence {i}"}
        for i in range(20)
    ]
    first = select_rows(rows, locale="hi", secret=SECRET, max_clips=5, max_clips_per_speaker=0)
    second = select_rows(list(reversed(rows)), locale="hi", secret=SECRET, max_clips=5, max_clips_per_speaker=0)
    assert [x["path"] for x in first] == [x["path"] for x in second]
    assert len(first) == 5
    assert {x["path"] for x in first} != {x["path"] for x in rows[:5]}


def test_stage_requires_manual_terms_review(tmp_path):
    release = write_release(tmp_path, "as", [
        {"client_id": "opaque-a", "path": "a.mp3", "sentence": "অসমীয়া"},
    ])
    try:
        stage([("as", release)], tmp_path / "out", secret=SECRET, terms_reviewed=False)
    except ValueError as exc:
        assert "terms" in str(exc).lower()
        return
    raise AssertionError("staging must require explicit operator term review")


def test_stage_merges_languages_and_never_writes_raw_client_ids(tmp_path):
    as_release = write_release(tmp_path, "as", [
        {"client_id": "opaque-shared-client", "path": "as_1.mp3", "sentence": "অসমীয়া বাক্য"},
        {"client_id": "opaque-as-only", "path": "as_2.mp3", "sentence": "আৰু এটা বাক্য"},
    ])
    bn_release = write_release(tmp_path, "bn", [
        {"client_id": "opaque-shared-client", "path": "bn_1.mp3", "sentence": "বাংলা বাক্য"},
        {"client_id": "opaque-bn-only", "path": "bn_2.mp3", "sentence": "আরেকটি বাক্য"},
    ])
    output = tmp_path / "out"
    with patch("shutil.which", return_value="/usr/bin/ffmpeg"), patch(
        "subprocess.run", side_effect=fake_ffmpeg
    ):
        report = stage(
            [("as", as_release), ("bn", bn_release)],
            output,
            secret=SECRET,
            terms_reviewed=True,
        )
    assert report["status"] == "PASS"
    assert report["rows_by_split"]["train"] + report["rows_by_split"]["dev"] + report["rows_by_split"]["test"] == 4
    records = []
    for split in ("train", "dev", "test"):
        path = output / "manifests" / f"{split}.jsonl"
        assert path.is_file()
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            records.append(record)
            assert "client_id" not in record
            assert "source_row_id" not in record
            assert "source_clip_path" not in record
            assert record["license"] == "CC0-1.0"
            assert record["license_status"] == "operator_reviewed_cc0_and_dataset_restrictions"
            assert len(record["speaker_key_hmac_sha256"]) == 64
            audio = output / record["audio"]
            assert audio.is_file()
            with wave.open(str(audio), "rb") as wav:
                assert wav.getframerate() == 16000
                assert wav.getnchannels() == 1
                assert wav.getsampwidth() == 2
    shared = [r for r in records if r["speaker_key_hmac_sha256"] ==
              opaque_speaker_key("opaque-shared-client", SECRET)]
    assert {r["language"] for r in shared} == {"as", "bn"}
    assert len({r["split"] for r in shared}) == 1
    assert report["raw_client_ids_written"] is False
    serialized = "\n".join(json.dumps(r) for r in records)
    assert "opaque-shared-client" not in serialized
    assert "as_1.mp3" not in serialized
    assert report["speaker_intersections"] == {
        "train_dev": 0, "train_test": 0, "dev_test": 0
    }


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
