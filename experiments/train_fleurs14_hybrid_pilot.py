#!/usr/bin/env python3
"""Guarded fine-tuning runner for the SOVEREIGN FLEURS14 hybrid ASR pilot.

Default mode is a CPU-safe manifest preflight. Actual training requires an
explicit --execute flag and a CUDA GPU. It never accepts TEST manifests and
never connects to external experiment tracking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from fleurs14_manifest_contract import (
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_REVISION,
    FLEURS14_CONFIGS,
)


EXPECTED_LANGS = set(FLEURS14_CONFIGS.values())
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    """Hash large checkpoint/audio files without loading them fully into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_language_manifests(
    manifest_dir: Path,
    *,
    expected_split: str,
    require_audio: bool,
    audio_root: Path | None = None,
) -> tuple[list[str], dict[str, int], dict[str, set[str]], str]:
    if expected_split not in {"train", "validation"}:
        raise ValueError("Only train and validation manifests are permitted.")
    manifest_dir = manifest_dir.expanduser().resolve()
    if require_audio and audio_root is None:
        raise ValueError("audio_root is required when require_audio=True.")
    resolved_audio_root = audio_root.expanduser().resolve() if audio_root is not None else None
    paths: list[str] = []
    counts: dict[str, int] = {}
    hashes_by_representation: dict[str, set[str]] = {
        "staged_wav": set(),
        "source_file": set(),
        "source_waveform": set(),
    }
    exclusion_ledger_sha256: str | None = None

    for lang in sorted(EXPECTED_LANGS):
        path = manifest_dir / f"{lang}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {expected_split} manifest for {lang}: {path}")
        count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row: dict[str, Any] = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc

                if row.get("dataset") != DATASET_ID:
                    raise ValueError(f"Unexpected dataset in {path}:{line_number}")
                if row.get("dataset_revision") != DATASET_REVISION:
                    raise ValueError(f"Dataset revision mismatch in {path}:{line_number}")
                if row.get("license") != DATASET_LICENSE:
                    raise ValueError(f"Dataset licence mismatch in {path}:{line_number}")
                if row.get("source_split") != expected_split:
                    raise ValueError(
                        f"Split leakage: expected {expected_split}, found "
                        f"{row.get('source_split')!r} in {path}:{line_number}"
                    )
                if row.get("lang") != lang:
                    raise ValueError(f"NeMo language key mismatch in {path}:{line_number}")
                if not isinstance(row.get("text"), str) or not row["text"].strip():
                    raise ValueError(f"Empty transcript in {path}:{line_number}")
                duration = row.get("duration")
                if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
                    raise ValueError(f"Invalid duration in {path}:{line_number}")

                audio_path_value = str(row.get("audio_filepath", ""))
                if not audio_path_value:
                    raise ValueError(f"Missing audio_filepath in {path}:{line_number}")
                audio_path = Path(audio_path_value).expanduser().resolve()

                row_hashes = {
                    "staged_wav": row.get("audio_sha256"),
                    "source_file": row.get("source_audio_sha256"),
                    "source_waveform": row.get("source_waveform_sha256"),
                }
                source_hash_kind = row.get("source_audio_hash_kind")
                if source_hash_kind not in {"source_file_bytes", "normalized_16khz_waveform"}:
                    raise ValueError(
                        f"Missing or unsupported source-audio hash provenance in {path}:{line_number}"
                    )
                if (
                    source_hash_kind == "normalized_16khz_waveform"
                    and row_hashes["source_file"] != row_hashes["source_waveform"]
                ):
                    raise ValueError(
                        f"Normalized-waveform fallback hash must match source_waveform SHA-256 in {path}:{line_number}"
                    )
                for representation, digest in row_hashes.items():
                    if not isinstance(digest, str) or not SHA_RE.fullmatch(digest):
                        raise ValueError(
                            f"Invalid {representation} SHA-256 in {path}:{line_number}"
                        )
                    if digest in hashes_by_representation[representation]:
                        raise ValueError(
                            f"Duplicate {representation} SHA-256 within {expected_split}: {digest}"
                        )

                row_ledger_sha256 = row.get("exclusion_ledger_sha256")
                if not isinstance(row_ledger_sha256, str) or not SHA_RE.fullmatch(row_ledger_sha256):
                    raise ValueError(f"Invalid exclusion-ledger SHA-256 in {path}:{line_number}")
                if exclusion_ledger_sha256 is None:
                    exclusion_ledger_sha256 = row_ledger_sha256
                elif row_ledger_sha256 != exclusion_ledger_sha256:
                    raise ValueError(
                        f"Mixed exclusion-ledger SHA-256 values in {expected_split} manifests"
                    )

                if require_audio:
                    if not audio_path.is_file():
                        raise FileNotFoundError(f"Missing staged audio file in {path}:{line_number}")
                    try:
                        audio_path.relative_to(resolved_audio_root)
                    except ValueError as exc:
                        raise ValueError(
                            f"Audio path escapes staged audio root in {path}:{line_number}"
                        ) from exc
                    actual_digest = hashlib.sha256(audio_path.read_bytes()).hexdigest()
                    if actual_digest != row_hashes["staged_wav"]:
                        raise ValueError(
                            f"Audio SHA-256 mismatch in {path}:{line_number}: "
                            f"manifest={row_hashes['staged_wav']}, actual={actual_digest}"
                        )

                for representation, digest in row_hashes.items():
                    hashes_by_representation[representation].add(digest)
                count += 1

        if count == 0:
            raise ValueError(f"Empty {expected_split} manifest for {lang}")
        paths.append(str(path))
        counts[lang] = count

    if exclusion_ledger_sha256 is None:
        raise ValueError(f"Missing exclusion-ledger hash in {expected_split} manifests")
    return paths, counts, hashes_by_representation, exclusion_ledger_sha256


def validate_pilot_manifests(
    train_dir: Path,
    validation_dir: Path,
    *,
    require_audio: bool,
    audio_root: Path | None = None,
    exclusion_ledger_path: Path,
) -> dict:
    train_paths, train_counts, train_hashes, train_ledger_sha256 = read_language_manifests(
        train_dir, expected_split="train", require_audio=require_audio, audio_root=audio_root
    )
    validation_paths, validation_counts, validation_hashes, validation_ledger_sha256 = read_language_manifests(
        validation_dir, expected_split="validation", require_audio=require_audio, audio_root=audio_root
    )
    if train_ledger_sha256 != validation_ledger_sha256:
        raise ValueError("TRAIN and DEV manifests were built with different exclusion ledgers")

    ledger_path = exclusion_ledger_path.expanduser().resolve()
    if not ledger_path.is_file():
        raise FileNotFoundError(f"FLEURS exclusion ledger not found: {ledger_path}")
    actual_ledger_sha256 = sha256_file(ledger_path)
    if actual_ledger_sha256 != train_ledger_sha256:
        raise ValueError(
            "Manifest exclusion-ledger SHA-256 does not match the supplied ledger file"
        )
    # Reuse the materializer's strict pinned-schema and hash validation rather
    # than trusting an arbitrary JSON file merely because its digest is present.
    from prepare_fleurs14_manifest import _load_exclusion_ledger
    ledger, _, _, validation_global, publisher_test_global = _load_exclusion_ledger(ledger_path)
    if not validation_global or not publisher_test_global:
        raise ValueError("FLEURS exclusion ledger has empty historical validation or publisher-test hashes")
    if ledger.get("dataset_id") != DATASET_ID or ledger.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("FLEURS exclusion ledger is not pinned to the training dataset revision")

    # Independently re-check every manifest against the ledger. Do not rely
    # solely on the materializer having filtered rows correctly: manifests can
    # be hand-edited after materialization.
    for split_name, hashes_by_representation in (
        ("TRAIN", train_hashes),
        ("DEV", validation_hashes),
    ):
        for representation, hashes in hashes_by_representation.items():
            test_overlap = hashes.intersection(publisher_test_global)
            if test_overlap:
                raise ValueError(
                    f"{split_name} contains historical publisher TEST exposure "
                    f"hashes in {representation}: {len(test_overlap)}"
                )
            validation_overlap = hashes.intersection(validation_global)
            if validation_overlap:
                raise ValueError(
                    f"{split_name} contains historically exposed validation "
                    f"hashes in {representation}: {len(validation_overlap)}"
                )

    overlaps = {
        representation: train_hashes[representation].intersection(validation_hashes[representation])
        for representation in ("staged_wav", "source_file", "source_waveform")
    }
    nonzero = {name: len(values) for name, values in overlaps.items() if values}
    if nonzero:
        raise ValueError(f"Audio leakage between TRAIN and DEV manifests by hash representation: {nonzero}")
    return {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "languages": sorted(EXPECTED_LANGS),
        "train_manifest_paths": train_paths,
        "validation_manifest_paths": validation_paths,
        "train_examples_by_language": train_counts,
        "validation_examples_by_language": validation_counts,
        "train_examples": sum(train_counts.values()),
        "validation_examples": sum(validation_counts.values()),
        "train_validation_audio_hash_overlap": 0,
        "train_validation_source_hash_overlap": 0,
        "train_validation_waveform_hash_overlap": 0,
        "exclusion_ledger_sha256": train_ledger_sha256,
        "exclusion_ledger_file_verified": True,
        "historical_validation_exposure_hashes": len(validation_global),
        "historical_publisher_test_exposure_hashes": len(publisher_test_global),
        "test_split_accessed": False,
        "source_split_boundary": "FLEURS publisher TRAIN vs publisher validation; publisher states train speakers differ from dev/test",
    }


def run_training(args: argparse.Namespace, preflight: dict) -> dict:
    import torch
    import pytorch_lightning as pl
    from omegaconf import OmegaConf
    from pytorch_lightning.callbacks import ModelCheckpoint
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for --execute; no CPU training fallback is permitted.")
    if args.max_steps < 100 or args.max_steps > 20000:
        raise ValueError("max_steps must be between 100 and 20000 for this guarded pilot.")
    if args.batch_size < 1 or args.batch_size > 16:
        raise ValueError("batch_size must be between 1 and 16.")
    if not 1e-7 <= args.learning_rate <= 1e-3:
        raise ValueError("learning_rate is outside the guarded pilot range.")

    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    digest = sha256_file(checkpoint)
    expected = "5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426"
    if digest != expected:
        raise ValueError(f"600M base checkpoint checksum mismatch: {digest}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    model = EncDecHybridRNNTCTCBPEModel.restore_from(
        restore_path=str(checkpoint),
        map_location=torch.device("cuda:0"),
    )
    tokenizer_languages = set(str(x) for x in model.tokenizer.tokenizers_dict.keys())
    if not EXPECTED_LANGS.issubset(tokenizer_languages):
        raise RuntimeError(
            f"Base checkpoint lacks FLEURS language tokenizer keys: "
            f"{sorted(EXPECTED_LANGS - tokenizer_languages)}"
        )

    train_cfg = OmegaConf.create({
        "manifest_filepath": preflight["train_manifest_paths"],
        "sample_rate": 16000,
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "max_duration": 30.0,
        "min_duration": 0.2,
        "is_tarred": False,
        "bucketing_strategy": "synced_randomized",
        "bucketing_batch_size": None,
        "is_concat": True,
        "concat_sampling_technique": "temperature",
        "concat_sampling_temperature": 1e9,
        "return_language_id": True,
    })
    validation_cfg = OmegaConf.create({
        "manifest_filepath": preflight["validation_manifest_paths"],
        "sample_rate": 16000,
        "batch_size": args.batch_size,
        "shuffle": False,
        "use_start_end_token": False,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "is_concat": True,
        "return_language_id": True,
    })

    model.cfg.optim.lr = float(args.learning_rate)
    model.cfg.optim.sched.warmup_steps = min(500, max(1, args.max_steps // 10))
    model.cfg.compute_eval_loss = False
    model.cfg.log_prediction = False
    model.setup_training_data(train_data_config=train_cfg)
    model.setup_validation_data(val_data_config=validation_cfg)

    if args.freeze_encoder:
        for parameter in model.encoder.parameters():
            parameter.requires_grad = False

    precision = "bf16-mixed" if torch.cuda.is_bf16_supported() else "16-mixed"
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(args.output_dir / "checkpoints"),
        filename="sovereign-fleurs14-{step}-{val_wer:.4f}",
        monitor="val_wer",
        mode="min",
        save_top_k=2,
        save_last=True,
        save_on_train_epoch_end=False,
    )
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_steps=args.max_steps,
        precision=precision,
        accumulate_grad_batches=args.accumulate_grad_batches,
        gradient_clip_val=1.0,
        log_every_n_steps=25,
        check_val_every_n_epoch=None,
        val_check_interval=min(500, args.max_steps),
        enable_checkpointing=True,
        logger=False,
        callbacks=[checkpoint_callback],
        default_root_dir=str(args.output_dir),
        num_sanity_val_steps=0,
    )
    # Evaluate the untouched foundation checkpoint on the exact same DEV set
    # before changing any weights. This gives the adaptation run a matched
    # baseline rather than relying on a post-training metric alone.
    baseline_rows = trainer.validate(model, verbose=False)
    if not baseline_rows or "val_wer" not in baseline_rows[0]:
        raise RuntimeError("Baseline DEV validation did not return val_wer; refusing an unmeasured adaptation run.")
    baseline_val_wer = float(baseline_rows[0]["val_wer"])

    trainer.fit(model)

    best_path = checkpoint_callback.best_model_path
    if not best_path:
        raise RuntimeError("Training finished without a monitored best checkpoint.")
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["state_dict"], strict=True)
    candidate_path = args.output_dir / "SOVEREIGN-FLEURS14-hybrid-candidate.nemo"
    model.save_to(str(candidate_path))
    candidate_sha = hashlib.sha256(candidate_path.read_bytes()).hexdigest()

    result = {
        "status": "completed",
        "model_role": "14-language FLEURS read-speech specialist candidate",
        "promotion_policy": "never replace the protected 22-language base without independent all-22 evaluation and regression checks",
        "global_22_language_base_overwritten": False,
        "publisher_test_split_accessed": False,
        "base_checkpoint_sha256": digest,
        "candidate_checkpoint_sha256": candidate_sha,
        "candidate_checkpoint": str(candidate_path),
        "seed": args.seed,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "accumulate_grad_batches": args.accumulate_grad_batches,
        "learning_rate": args.learning_rate,
        "encoder_frozen": bool(args.freeze_encoder),
        "precision": precision,
        "gpu_name": torch.cuda.get_device_name(0),
        "train_examples": preflight["train_examples"],
        "validation_examples": preflight["validation_examples"],
        "train_examples_by_language": preflight["train_examples_by_language"],
        "validation_examples_by_language": preflight["validation_examples_by_language"],
        "publisher_test_split_accessed": False,
        "wandb_or_external_logger_enabled": False,
        "best_checkpoint_path": best_path,
        "baseline_val_wer": baseline_val_wer,
        "best_val_wer": float(checkpoint_callback.best_model_score.item())
        if checkpoint_callback.best_model_score is not None else None,
        "best_minus_baseline_val_wer": (
            float(checkpoint_callback.best_model_score.item()) - baseline_val_wer
            if checkpoint_callback.best_model_score is not None else None
        ),
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest-dir", type=Path, required=True)
    parser.add_argument("--validation-manifest-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--exclusion-ledger", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulate-grad-batches", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--freeze-encoder", dest="freeze_encoder", action="store_true")
    parser.add_argument("--unfreeze-encoder", dest="freeze_encoder", action="store_false")
    parser.set_defaults(freeze_encoder=True)
    args = parser.parse_args()

    if args.execute == args.dry_run:
        raise ValueError("Choose exactly one of --dry-run or --execute.")
    preflight = validate_pilot_manifests(
        args.train_manifest_dir,
        args.validation_manifest_dir,
        require_audio=True,
        audio_root=args.audio_root,
        exclusion_ledger_path=args.exclusion_ledger,
    )
    print(json.dumps({
        "preflight_status": "passed",
        "dataset": preflight["dataset"],
        "revision": preflight["revision"],
        "language_count": len(preflight["languages"]),
        "train_examples": preflight["train_examples"],
        "validation_examples": preflight["validation_examples"],
        "train_examples_by_language": preflight["train_examples_by_language"],
        "validation_examples_by_language": preflight["validation_examples_by_language"],
        "train_validation_audio_hash_overlap": preflight["train_validation_audio_hash_overlap"],
        "test_split_accessed": False,
    }, indent=2, sort_keys=True))
    if args.dry_run:
        return
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required with --execute")
    result = run_training(args, preflight)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
