#!/usr/bin/env python3
"""Run matched SOVEREIGN CTC student ablations and report DEV-only results.

Arms:
  S0: ground-truth-only supervised baseline.
  S1: ground truth + accepted multi-teacher targets, uniform example weights.
  S2: same targets as S1, confidence-weighted example losses.

All arms share the exact model/processor revision, manifests, optimizer settings,
seed, batch size, and optimizer-update budget. TEST is never loaded or evaluated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ARMS = (
    ("S0_supervised", "Ground-truth-only supervised control", ("--ground-truth-only", "--uniform-target-weights")),
    ("S1_multiteacher_uniform", "Multi-teacher targets, uniform weights", ("--uniform-target-weights",)),
    ("S2_multiteacher_confidence", "Multi-teacher targets, confidence weights", ()),
)
REQUIRED = ("audio_sha256", "audio_path", "language", "speaker_hmac", "license",
            "license_source", "dataset_id", "dataset_revision")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hex64(value: Any, field: str, row_no: int) -> str:
    value = str(value or "").lower()
    if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
        raise ValueError(f"manifest row {row_no}: {field} must be 64-character SHA/HMAC-SHA256 hex")
    return value


def validate_inputs(train_rows: list[dict[str, Any]], dev_rows: list[dict[str, Any]],
                    audio_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate fixed TRAIN/DEV provenance and materialize safe absolute audio paths."""
    if not train_rows or not dev_rows:
        raise ValueError("TRAIN and DEV manifests must both be non-empty")
    audio_root = audio_root.resolve()
    if not audio_root.is_dir():
        raise NotADirectoryError(f"Audio root is not a directory: {audio_root}")
    seen_audio: dict[str, str] = {}
    speakers: dict[str, str] = {}
    normalized: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    dataset_revisions: set[tuple[str, str]] = set()
    languages: set[str] = set()
    counts = {"ground_truth": 0, "teacher_consensus": 0}

    for expected_split, rows in (("train", train_rows), ("dev", dev_rows)):
        local_audio: set[str] = set()
        for i, row in enumerate(rows, 1):
            if str(row.get("split", "")).lower() != expected_split:
                raise ValueError(f"{expected_split} manifest row {i} has unexpected split={row.get('split')!r}")
            for field in REQUIRED:
                if not str(row.get(field) or "").strip():
                    raise ValueError(f"{expected_split} manifest row {i} is missing {field}")
            audio_hash = _hex64(row["audio_sha256"], "audio_sha256", i)
            speaker = _hex64(row["speaker_hmac"], "speaker_hmac", i)
            if audio_hash in local_audio:
                raise ValueError(f"duplicate audio SHA in {expected_split}: {audio_hash}")
            local_audio.add(audio_hash)
            if audio_hash in seen_audio and seen_audio[audio_hash] != expected_split:
                raise ValueError("Audio SHA-256 leakage between TRAIN and DEV")
            seen_audio[audio_hash] = expected_split
            if speaker in speakers and speakers[speaker] != expected_split:
                raise ValueError("Speaker HMAC leakage between TRAIN and DEV")
            speakers[speaker] = expected_split
            dataset_revisions.add((str(row["dataset_id"]), str(row["dataset_revision"])))
            languages.add(str(row["language"]))
            declared_audio = Path(str(row["audio_path"]))
            audio_path = (declared_audio if declared_audio.is_absolute()
                          else audio_root / declared_audio).resolve()
            if audio_root != audio_path and audio_root not in audio_path.parents:
                raise ValueError(f"{expected_split} row {i}: audio_path escapes --audio-root")
            if not audio_path.is_file():
                raise FileNotFoundError(f"{expected_split} row {i}: audio file not found: {audio_path}")
            if sha256_file(audio_path) != audio_hash:
                raise ValueError(f"{expected_split} row {i}: audio bytes do not match audio_sha256")
            normalized_row = dict(row)
            normalized_row["audio_path"] = str(audio_path)
            normalized[expected_split].append(normalized_row)
            target_field = "target_text" if expected_split == "train" else "transcript"
            if not str(row.get(target_field) or "").strip():
                raise ValueError(f"{expected_split} manifest row {i} has empty {target_field}")
            if expected_split == "train":
                source = str(row.get("target_source") or "")
                if source not in counts:
                    raise ValueError(f"TRAIN row {i} has unknown target_source={source!r}")
                counts[source] += 1
                if source == "teacher_consensus":
                    confidence = float(row.get("target_confidence", 0.0))
                    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                        raise ValueError(f"TRAIN row {i} has invalid target_confidence")

    if len(dataset_revisions) != 1:
        raise ValueError("TRAIN/DEV must use one dataset_id and one immutable dataset_revision")
    for _, revision in dataset_revisions:
        if revision.lower() in {"main", "master", "latest", "stable", "unknown", "tbd"}:
            raise ValueError("dataset_revision must be an immutable revision, not a moving label")
    if counts["ground_truth"] < 1:
        raise ValueError("S0 requires at least one ground-truth TRAIN row")
    if counts["teacher_consensus"] < 1:
        raise ValueError("S1/S2 require at least one accepted teacher_consensus TRAIN row")
    dataset_id, dataset_revision = next(iter(dataset_revisions))
    return {
        "train_rows": len(train_rows), "dev_rows": len(dev_rows),
        "ground_truth_rows": counts["ground_truth"],
        "teacher_consensus_rows": counts["teacher_consensus"],
        "languages": sorted(languages), "dataset_id": dataset_id,
        "dataset_revision": dataset_revision, "test_accessed": False,
        "speaker_disjoint_train_dev": True,
    }, normalized["train"], normalized["dev"]


def build_command(args: argparse.Namespace, arm_flags: tuple[str, ...], seed: int,
                  output_dir: Path, trainer_path: Path) -> list[str]:
    cmd = [sys.executable, str(trainer_path),
           "--train-manifest", str(args.train_manifest.resolve()),
           "--dev-manifest", str(args.dev_manifest.resolve()),
           "--model-id", args.model_id, "--revision", args.revision,
           "--output-dir", str(output_dir), "--epochs", str(max(args.epochs, args.max_steps)),
           "--batch-size", str(args.batch_size), "--learning-rate", str(args.learning_rate),
           "--weight-decay", str(args.weight_decay), "--max-steps", str(args.max_steps),
           "--sample-rate", str(args.sample_rate), "--device", args.device, "--seed", str(seed)]
    if args.processor_id:
        cmd.extend(["--processor-id", args.processor_id])
    if args.processor_revision:
        cmd.extend(["--processor-revision", args.processor_revision])
    cmd.extend(arm_flags)
    return cmd


def _metric(summary_path: Path) -> dict[str, Any]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed":
        raise RuntimeError(f"Training summary is not completed: {summary_path}")
    if summary.get("test_accessed") is not False:
        raise RuntimeError(f"Training summary does not certify TEST isolation: {summary_path}")
    if int(summary.get("global_step", -1)) <= 0:
        raise RuntimeError(f"No optimizer steps completed: {summary_path}")
    best_meta_path = summary_path.parent / "best" / "training_metadata.json"
    meta = json.loads(best_meta_path.read_text(encoding="utf-8"))
    if meta.get("test_accessed") is not False:
        raise RuntimeError(f"Best checkpoint metadata does not certify TEST isolation: {best_meta_path}")
    return {
        "global_step": int(summary["global_step"]),
        "best_dev_wer_percent": float(summary["best_dev_wer_percent"]),
        "best_dev_cer_percent": float(meta["dev_metrics"]["micro_CER_percent"]),
        "dev_metrics": meta["dev_metrics"],
        "checkpoint_epoch": int(meta["epoch"]),
        "checkpoint_step": int(meta["global_step"]),
    }


def summarize(results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"arms": {}, "paired_deltas": {}, "test_accessed": False}
    for arm, runs in results.items():
        wers = [r["best_dev_wer_percent"] for r in runs]
        cers = [r["best_dev_cer_percent"] for r in runs]
        summary["arms"][arm] = {
            "seeds": [r["seed"] for r in runs],
            "mean_dev_wer_percent": statistics.mean(wers),
            "sd_dev_wer_percent": statistics.stdev(wers) if len(wers) > 1 else 0.0,
            "mean_dev_cer_percent": statistics.mean(cers),
            "sd_dev_cer_percent": statistics.stdev(cers) if len(cers) > 1 else 0.0,
            "runs": runs,
            "per_language": {},
        }
        languages = sorted({lang for run in runs for lang in run.get("dev_metrics", {}).get("per_language", {})})
        for language in languages:
            lang_rows = [run.get("dev_metrics", {}).get("per_language", {})[language] for run in runs
                         if language in run.get("dev_metrics", {}).get("per_language", {})]
            lang_wers = [float(row["WER"]) for row in lang_rows]
            lang_cers = [float(row["CER"]) for row in lang_rows]
            summary["arms"][arm]["per_language"][language] = {
                "runs": len(lang_rows),
                "mean_dev_wer_percent": statistics.mean(lang_wers),
                "sd_dev_wer_percent": statistics.stdev(lang_wers) if len(lang_wers) > 1 else 0.0,
                "mean_dev_cer_percent": statistics.mean(lang_cers),
                "sd_dev_cer_percent": statistics.stdev(lang_cers) if len(lang_cers) > 1 else 0.0,
            }
    by_seed = {arm: {r["seed"]: r for r in runs} for arm, runs in results.items()}
    if all("S0_supervised" in by_seed and arm in by_seed for arm in ("S1_multiteacher_uniform", "S2_multiteacher_confidence")):
        for arm in ("S1_multiteacher_uniform", "S2_multiteacher_confidence"):
            common = sorted(set(by_seed["S0_supervised"]) & set(by_seed[arm]))
            wer_delta = [by_seed["S0_supervised"][s]["best_dev_wer_percent"] - by_seed[arm][s]["best_dev_wer_percent"] for s in common]
            cer_delta = [by_seed["S0_supervised"][s]["best_dev_cer_percent"] - by_seed[arm][s]["best_dev_cer_percent"] for s in common]
            summary["paired_deltas"][arm] = {
                "paired_seeds": common,
                "mean_WER_improvement_vs_S0_percentage_points": statistics.mean(wer_delta),
                "mean_CER_improvement_vs_S0_percentage_points": statistics.mean(cer_delta),
            }
    return summary


def write_report(path: Path, config: dict[str, Any], results: dict[str, list[dict[str, Any]]], overall: dict[str, Any]) -> None:
    lines = ["# SOVEREIGN Student Ablation Results", "",
             "**Evaluation boundary:** DEV only. TEST was not loaded, scored, or used for model selection.", "",
             "## Fixed experiment configuration", "",
             f"- Student: `{config['model_id']}` at `{config['revision']}`",
             f"- Dataset: `{config['dataset']['dataset_id']}` revision `{config['dataset']['dataset_revision']}`",
             f"- TRAIN/DEV rows: {config['dataset']['train_rows']} / {config['dataset']['dev_rows']}",
             f"- Ground-truth / accepted teacher rows: {config['dataset']['ground_truth_rows']} / {config['dataset']['teacher_consensus_rows']}",
             f"- Seeds: `{', '.join(map(str, config['seeds']))}`; updates per run: {config['max_steps']}",
             f"- Batch size: {config['batch_size']}; learning rate: {config['learning_rate']}; weight decay: {config['weight_decay']}; device: `{config['device']}`",
             "", "## Results", "",
             "| Arm | Mean DEV WER % (SD) | Mean DEV CER % (SD) | Runs |",
             "|---|---:|---:|---:|"]
    labels = {name: label for name, label, _ in ARMS}
    for arm, data in overall["arms"].items():
        lines.append(f"| {labels[arm]} | {data['mean_dev_wer_percent']:.3f} ({data['sd_dev_wer_percent']:.3f}) | {data['mean_dev_cer_percent']:.3f} ({data['sd_dev_cer_percent']:.3f}) | {len(data['runs'])} |")
    lines += ["", "Positive paired improvement means the multi-teacher arm reduced error relative to S0.", "",
              "| Comparison | Mean paired WER improvement (pp) | Mean paired CER improvement (pp) |", "|---|---:|---:|"]
    for arm, delta in overall["paired_deltas"].items():
        lines.append(f"| {labels[arm]} vs S0 | {delta['mean_WER_improvement_vs_S0_percentage_points']:.3f} | {delta['mean_CER_improvement_vs_S0_percentage_points']:.3f} |")
    lines += ["", "## Per-seed runs", "", "| Arm | Seed | Updates | Best DEV WER % | Best DEV CER % |", "|---|---:|---:|---:|---:|"]
    for arm, runs in results.items():
        for run in runs:
            lines.append(f"| {labels[arm]} | {run['seed']} | {run['global_step']} | {run['best_dev_wer_percent']:.3f} | {run['best_dev_cer_percent']:.3f} |")
    lines += ["", "## Per-language DEV results", "",
              "| Arm | Language | Mean WER % (SD) | Mean CER % (SD) |", "|---|---|---:|---:|"]
    for arm, data in overall["arms"].items():
        for language, metrics in data["per_language"].items():
            lines.append(f"| {labels[arm]} | {language} | {metrics['mean_dev_wer_percent']:.3f} ({metrics['sd_dev_wer_percent']:.3f}) | {metrics['mean_dev_cer_percent']:.3f} ({metrics['sd_dev_cer_percent']:.3f}) |")
    lines += ["", "## Interpretation safeguards", "",
              "- This is a matched optimizer-update comparison, not a claim that the arms see identical examples per update; S0 intentionally has fewer rows because it excludes pseudo-labels.",
              "- Report the paired seed differences and language-level slices; do not infer statistical significance from a small seed count.",
              "- The checkpoint is selected on DEV micro-WER only. Do not tune on TEST.",
              "- A better DEV score is evidence for follow-up evaluation, not proof of generalization or deployment readiness.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run matched SOVEREIGN S0/S1/S2 student ablations.")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True, help="Root containing relative or absolute audio_path values within the dataset root.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True, help="Immutable model commit/revision, not a floating branch/tag.")
    parser.add_argument("--processor-id", default=None)
    parser.add_argument("--processor-revision", default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[29, 47, 71])
    parser.add_argument("--max-steps", type=int, default=100, help="Same optimizer-update budget for every arm and seed.")
    parser.add_argument("--epochs", type=int, default=0, help="Minimum epoch allowance; runner expands it to ensure max_steps can be reached.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    if args.max_steps < 1 or args.batch_size < 1 or args.epochs < 0 or args.learning_rate <= 0 or args.weight_decay < 0:
        raise SystemExit("max-steps/batch-size must be positive; epochs/weight-decay non-negative; learning-rate positive")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
        raise SystemExit("--revision must be a 40-character immutable model commit SHA")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        raise SystemExit("--seeds must be non-empty and unique")
    if args.processor_id and not args.processor_revision:
        raise SystemExit("A separate --processor-id requires an immutable --processor-revision")
    if args.processor_revision and not re.fullmatch(r"[0-9a-fA-F]{40}", args.processor_revision):
        raise SystemExit("--processor-revision must be a 40-character immutable commit SHA")

    source_train_rows, source_dev_rows = read_jsonl(args.train_manifest), read_jsonl(args.dev_manifest)
    dataset_summary, train_rows, dev_rows = validate_inputs(source_train_rows, source_dev_rows, args.audio_root)
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise SystemExit(f"Output directory is not empty; choose a new path: {args.output_root}")
    args.output_root.mkdir(parents=True, exist_ok=True)

    runtime_input_dir = args.output_root / "runtime_manifests"
    runtime_input_dir.mkdir(parents=True, exist_ok=True)
    runtime_train_manifest = runtime_input_dir / "train.jsonl"
    runtime_dev_manifest = runtime_input_dir / "dev.jsonl"
    for path, rows in ((runtime_train_manifest, train_rows), (runtime_dev_manifest, dev_rows)):
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    trainer_path = Path(__file__).resolve().with_name("train_ctc_student.py")
    if not trainer_path.is_file():
        raise FileNotFoundError(f"Student trainer not found beside runner: {trainer_path}")
    config = {
        "model_id": args.model_id, "revision": args.revision,
        "processor_id": args.processor_id or args.model_id,
        "processor_revision": args.processor_revision or args.revision,
        "train_manifest": str(args.train_manifest.resolve()),
        "train_manifest_sha256": sha256_file(args.train_manifest),
        "dev_manifest": str(args.dev_manifest.resolve()),
        "dev_manifest_sha256": sha256_file(args.dev_manifest),
        "audio_root": str(args.audio_root.resolve()),
        "runtime_train_manifest_sha256": sha256_file(runtime_train_manifest),
        "runtime_dev_manifest_sha256": sha256_file(runtime_dev_manifest),
        "trainer_sha256": sha256_file(trainer_path),
        "dataset": dataset_summary, "seeds": args.seeds,
        "max_steps": args.max_steps, "epochs_minimum": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "sample_rate": args.sample_rate,
        "device": args.device, "test_accessed": False,
        "arm_definitions": {name: {"label": label, "flags": list(flags)} for name, label, flags in ARMS},
    }
    (args.output_root / "experiment_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    results: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in ARMS}
    for arm_name, arm_label, arm_flags in ARMS:
        for seed in args.seeds:
            run_dir = args.output_root / arm_name / f"seed-{seed}"
            command = build_command(args, arm_flags, seed, run_dir, trainer_path)
            command[command.index("--train-manifest") + 1] = str(runtime_train_manifest)
            command[command.index("--dev-manifest") + 1] = str(runtime_dev_manifest)
            print(f"\n=== {arm_name} | seed={seed} | {arm_label} ===", flush=True)
            subprocess.run(command, check=True)
            metrics = _metric(run_dir / "training_summary.json")
            if metrics["global_step"] != args.max_steps:
                raise RuntimeError(f"{arm_name}/seed-{seed}: completed {metrics['global_step']} updates, expected {args.max_steps}")
            metrics["arm"] = arm_name
            metrics["seed"] = seed
            results[arm_name].append(metrics)
            print(json.dumps({"arm": arm_name, "seed": seed, "dev_wer": metrics["best_dev_wer_percent"],
                              "dev_cer": metrics["best_dev_cer_percent"], "updates": metrics["global_step"]}), flush=True)

    overall = summarize(results)
    overall["experiment_config"] = config
    (args.output_root / "comparison.json").write_text(json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(args.output_root / "comparison.md", config, results, overall)
    print(json.dumps({"status": "completed", "comparison_json": str(args.output_root / "comparison.json"),
                      "comparison_markdown": str(args.output_root / "comparison.md"),
                      "test_accessed": False}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
