#!/usr/bin/env python3
"""Tune Whisper beam count on dev speakers, then evaluate test speakers once."""
from __future__ import annotations
import argparse, csv, json, os, random, statistics, time
from pathlib import Path
from typing import Any
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from huggingface_hub import HfApi, snapshot_download
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer, WhisperTokenizerFast
from run_bhojpuri_open_baseline import normalize, read_jsonl, score, speaker_cluster_bootstrap_ci

MODEL_ID = "Aditya109/whisper-small-bhojpuri-merged"
BEAMS = (1, 2, 4)
MAX_NEW_TOKENS = 200
SEED = 20270102

def load_audio_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.size == 0:
        raise ValueError(f"empty audio: {path}")
    mono = audio.mean(axis=1, dtype=np.float32)
    if sr != 16000:
        from math import gcd
        g = gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    if mono.size < 1600:
        raise ValueError(f"audio shorter than 100 ms: {path}")
    return mono

def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    good = [r for r in rows if r.get("scorable")]
    if not good:
        raise ValueError("no scorable references")
    rw = sum(int(r["reference_words"]) for r in good)
    we = sum(int(r["word_edits"]) for r in good)
    rc = sum(int(r["reference_graphemes"]) for r in good)
    ce = sum(int(r["char_edits"]) for r in good)
    return {
        "utterances": len(rows),
        "scorable_utterances": len(good),
        "unscorable_utterances": len(rows) - len(good),
        "speakers": len({str(r["speaker_id"]) for r in rows}),
        "reference_words": rw, "word_edits": we,
        "reference_graphemes": rc, "char_edits": ce,
        "wer_micro": we / rw,
        "wer_macro": statistics.mean(float(r["wer"]) for r in good),
        "cer_micro": ce / rc,
        "cer_macro": statistics.mean(float(r["cer"]) for r in good),
    }

def select_dev_config(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise ValueError("empty dev leaderboard")
    return min(items, key=lambda x: (
        x["metrics"]["wer_micro"], x["metrics"]["wer_macro"],
        x["metrics"]["cer_micro"], x["num_beams"]
    ))

def decode(model, processor, root: Path, manifest: Path, beams: int, partition: str):
    rows = read_jsonl(manifest)
    if not rows or any(r.get("lang") != "bho" for r in rows):
        raise ValueError(f"{partition} must contain Bhojpuri rows")
    output, elapsed_total = [], 0.0
    start_all = time.perf_counter()
    for i, row in enumerate(rows, 1):
        sid = str(row["id"])
        path = (root / str(row["audio_filepath"])).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"missing/unsafe audio for {sid}")
        waveform = load_audio_16k(path)
        feats = processor.feature_extractor(
            waveform, sampling_rate=16000, return_tensors="pt"
        ).input_features
        start = time.perf_counter()
        with torch.inference_mode():
            ids = model.generate(
                feats, max_new_tokens=MAX_NEW_TOKENS,
                num_beams=beams, do_sample=False
            )
        elapsed = time.perf_counter() - start
        elapsed_total += elapsed
        hyp = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        m = score(str(row["text"]), hyp)
        output.append({
            "partition": partition, "num_beams": beams,
            "sample_id": sid, "speaker_id": str(row["speaker_id"]),
            "reference_raw": str(row["text"]),
            "reference_scored": normalize(str(row["text"])),
            "reference_scorable": bool(m["scorable"]),
            "hypothesis": hyp, "inference_seconds": elapsed, **m
        })
        if i % 10 == 0 or i == len(rows):
            print(f"{partition.upper()}_PROGRESS={i}/{len(rows)} beams={beams}", flush=True)
    print(f"{partition.upper()}_WALL_SECONDS={time.perf_counter()-start_all:.2f}")
    return output, elapsed_total

def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--dev-manifest", type=Path, required=True)
    p.add_argument("--test-manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-revision", default="main")
    args = p.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    torch.use_deterministic_algorithms(True, warn_only=True)

    root, out = args.root.resolve(), args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dev = read_jsonl(args.dev_manifest.resolve())
    test = read_jsonl(args.test_manifest.resolve())
    dev_speakers = {str(r["speaker_id"]) for r in dev}
    test_speakers = {str(r["speaker_id"]) for r in test}
    overlap = dev_speakers & test_speakers
    if overlap:
        raise ValueError(f"dev/test speaker leakage: {sorted(overlap)[:10]}")
    if not dev or not test:
        raise ValueError("dev and test must both be non-empty")

    revision = HfApi().model_info(MODEL_ID, revision=args.model_revision).sha
    print(f"MODEL_REPO={MODEL_ID}\nMODEL_REVISION={revision}")
    print(f"DEV_ROWS={len(dev)} DEV_SPEAKERS={len(dev_speakers)}")
    print(f"TEST_ROWS={len(test)} TEST_SPEAKERS={len(test_speakers)}")
    print("DEVICE=cpu")

    model_dir = Path(snapshot_download(repo_id=MODEL_ID, revision=revision))

    # Discover tokenizer assets instead of assuming a repo-root layout.
    repo_files = HfApi().list_repo_files(repo_id=MODEL_ID, revision=revision)
    fast_paths = [x for x in repo_files if Path(x).name == "tokenizer.json"]
    vocab_paths = [x for x in repo_files if Path(x).name == "vocab.json"]
    merge_paths = [x for x in repo_files if Path(x).name == "merges.txt"]
    fast_dirs = sorted(set(str(Path(x).parent) for x in fast_paths))
    slow_dirs = sorted(
        set(str(Path(x).parent) for x in vocab_paths)
        & set(str(Path(x).parent) for x in merge_paths)
    )
    if fast_dirs:
        tokenizer_subdir = fast_dirs[0]
        tokenizer_dir = model_dir if tokenizer_subdir in ("", ".") else model_dir / tokenizer_subdir
        tokenizer_kind = "fast-json"
    elif slow_dirs:
        tokenizer_subdir = slow_dirs[0]
        tokenizer_dir = model_dir if tokenizer_subdir in ("", ".") else model_dir / tokenizer_subdir
        tokenizer_kind = "slow-vocab-merges"
    else:
        raise RuntimeError(
            "No usable tokenizer asset set in pinned model snapshot: "
            f"tokenizer_json={fast_paths}, vocab={vocab_paths}, merges={merge_paths}; "
            f"repo_files={repo_files}"
        )
    print(f"TOKENIZER_KIND={tokenizer_kind}")
    print(f"TOKENIZER_SUBDIR={tokenizer_subdir or '<repo-root>'}")
    tokenizer_config = tokenizer_dir / "tokenizer_config.json"
    if tokenizer_config.is_file():
        config = json.loads(tokenizer_config.read_text(encoding="utf-8"))
        extra = config.get("extra_special_tokens")
        if isinstance(extra, list):
            config.pop("extra_special_tokens")
            tokenizer_config.write_text(
                json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"REMOVED_LEGACY_EXTRA_SPECIAL_TOKENS_LIST={len(extra)}")
    feature_extractor = WhisperFeatureExtractor.from_pretrained(
        model_dir, local_files_only=True
    )
    if tokenizer_kind == "fast-json":
        tokenizer = WhisperTokenizerFast.from_pretrained(
            tokenizer_dir,
            language="hi",
            task="transcribe",
            local_files_only=True,
        )
    else:
        tokenizer = WhisperTokenizer.from_pretrained(
            tokenizer_dir,
            language="hi",
            task="transcribe",
            local_files_only=True,
        )
    processor = WhisperProcessor(
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        model_dir, use_safetensors=True,
        torch_dtype=torch.float32, low_cpu_mem_usage=True
    ).to("cpu").eval()

    leaderboard, all_dev = [], []
    for beams in BEAMS:
        preds, seconds = decode(model, processor, root, args.dev_manifest, beams, "dev")
        m = metrics(preds)
        leaderboard.append({"num_beams": beams, "inference_seconds": seconds, "metrics": m})
        all_dev.extend(preds)
        print(json.dumps(leaderboard[-1], ensure_ascii=False), flush=True)

    selected = select_dev_config(leaderboard)
    print(f"SELECTED_NUM_BEAMS={selected['num_beams']} (DEV ONLY)", flush=True)
    test_predictions, test_seconds = decode(
        model, processor, root, args.test_manifest, int(selected["num_beams"]), "test"
    )
    test_metrics = metrics(test_predictions)
    boot_rows = [{
        "sample_id": r["sample_id"], "speaker_id": r["speaker_id"],
        "scorable": r["scorable"], "reference_words": r["reference_words"],
        "word_edits": r["word_edits"], "wer": r["wer"],
        "reference_graphemes": r["reference_graphemes"],
        "char_edits": r["char_edits"], "cer": r["cer"],
    } for r in test_predictions]
    ci = speaker_cluster_bootstrap_ci(boot_rows, resamples=10000, seed=SEED)
    write_csv(out / "dev_beam_predictions.csv", all_dev)
    write_csv(out / "test_predictions.csv", test_predictions)
    summary = {
        "status": "COMPLETED_DEV_SELECTED_WHISPER_BEAM_SEARCH",
        "model": MODEL_ID, "model_revision": revision,
        "model_language": "hi", "runtime": "Transformers / PyTorch CPU",
        "max_new_tokens": MAX_NEW_TOKENS, "decode_candidates": list(BEAMS),
        "dev_selection_rule": "minimum dev micro-WER, then macro-WER, then micro-CER, then smaller beam count",
        "dev_leaderboard": leaderboard, "selected_num_beams": int(selected["num_beams"]),
        "test_metrics": test_metrics, "test_inference_seconds": test_seconds,
        "test_speaker_cluster_bootstrap_95_ci": ci,
        "dev_speakers": len(dev_speakers), "test_speakers": len(test_speakers),
        "dev_test_speaker_overlap": 0,
        "caveats": [
            "Beam count is selected on dev speakers only; test is decoded once.",
            "This is inference-time decoding optimization, not fine-tuning.",
            "The checkpoint is an external Vaani-trained model; the evaluation pilot is AI4Bharat Rural Women ASR v2.",
            "The 500-clip pilot is not a population-representative Bhojpuri benchmark."
        ]
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
