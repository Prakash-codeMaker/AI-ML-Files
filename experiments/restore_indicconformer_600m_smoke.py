#!/usr/bin/env python3
"""CPU-only NeMo restore and synthetic forward smoke test for IndicConformer 600M.

This does not train, access datasets, read user speech, or produce transcripts.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

EXPECTED_SHA256 = "5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426"
EXPECTED_CLASS = "EncDecHybridRNNTCTCBPEModel"
EXPECTED_LANGUAGE_KEYS = {
    "as", "bn", "brx", "doi", "kok", "gu", "hi", "kn", "ks", "mai", "ml",
    "mr", "mni", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration-seconds", type=float, default=2.0)
    args = parser.parse_args()

    if args.duration_seconds <= 0 or args.duration_seconds > 5:
        raise ValueError("Synthetic test duration must be in (0, 5] seconds.")

    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    observed_hash = sha256_file(checkpoint)
    if observed_hash != EXPECTED_SHA256:
        raise ValueError(
            f"Checkpoint hash mismatch: expected {EXPECTED_SHA256}, got {observed_hash}"
        )

    import torch
    import nemo
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

    if EncDecHybridRNNTCTCBPEModel.__name__ != EXPECTED_CLASS:
        raise RuntimeError("Unexpected NeMo hybrid model class.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)

    started = time.time()
    model = EncDecHybridRNNTCTCBPEModel.restore_from(
        restore_path=str(checkpoint),
        map_location=torch.device("cpu"),
    )
    restore_seconds = time.time() - started

    languages = sorted(str(x) for x in model.tokenizer.tokenizers_dict.keys())
    missing = sorted(EXPECTED_LANGUAGE_KEYS.difference(languages))
    extra = sorted(set(languages).difference(EXPECTED_LANGUAGE_KEYS))
    if missing or extra or len(languages) != 22:
        raise RuntimeError(
            f"Tokenizer language mismatch: missing={missing}, extra={extra}, "
            f"count={len(languages)}"
        )

    parameter_count = sum(int(p.numel()) for p in model.parameters())
    model.eval()
    sample_rate = int(model.cfg.sample_rate)
    sample_count = int(round(sample_rate * args.duration_seconds))
    waveform = torch.zeros((1, sample_count), dtype=torch.float32, device="cpu")
    waveform_length = torch.tensor([sample_count], dtype=torch.long, device="cpu")

    # One short synthetic Hindi token sequence exercises the prediction network
    # and language-conditioned RNNT joint without touching any speech corpus.
    synthetic_target_ids = model.tokenizer.text_to_ids("नमस्ते", "hi")
    if not synthetic_target_ids:
        raise RuntimeError("Pinned Hindi tokenizer produced no synthetic target tokens.")
    synthetic_target_ids = synthetic_target_ids[: min(3, len(synthetic_target_ids))]
    targets = torch.tensor([synthetic_target_ids], dtype=torch.long, device="cpu")
    target_lengths = torch.tensor([len(synthetic_target_ids)], dtype=torch.long, device="cpu")
    language_ids = ["hi"]

    started = time.time()
    with torch.no_grad():
        processed, processed_length = model.preprocessor(
            input_signal=waveform,
            length=waveform_length,
        )
        encoded, encoded_length = model.encoder(
            audio_signal=processed,
            length=processed_length,
        )
        decoder_output, decoder_target_length, _ = model.decoder(
            targets=targets,
            target_length=target_lengths,
        )
        # Exercise the ordinary inference joint, not the fused training loss/WER path.
        # The latter requires a transcript-length and loss/metric training context.
        # Restore the in-memory setting after the smoke so the checkpoint config
        # is left untouched even if the forward call raises.
        original_fused_mode = bool(model.joint._fuse_loss_wer)
        try:
            model.joint._fuse_loss_wer = False
            rnnt_logits = model.joint(
                encoder_outputs=encoded,
                decoder_outputs=decoder_output,
                language_ids=language_ids,
            )
        finally:
            model.joint._fuse_loss_wer = original_fused_mode
        ctc_logits = model.ctc_decoder(
            encoder_output=encoded,
            language_ids=language_ids,
        )
        rnnt_finite = bool(torch.isfinite(rnnt_logits).all().item())
        ctc_finite = bool(torch.isfinite(ctc_logits).all().item())
    forward_seconds = time.time() - started

    if not rnnt_finite or not ctc_finite:
        raise RuntimeError("Synthetic hybrid RNNT/CTC forward produced non-finite values.")
    if rnnt_logits.ndim != 4 or rnnt_logits.shape[0] != 1:
        raise RuntimeError(f"Unexpected RNNT joint output shape: {tuple(rnnt_logits.shape)}")
    if ctc_logits.ndim != 3 or ctc_logits.shape[0] != 1:
        raise RuntimeError(f"Unexpected CTC logits shape: {tuple(ctc_logits.shape)}")
    if int(encoded_length[0].item()) <= 0:
        raise RuntimeError("Encoder returned an empty sequence.")
    if int(decoder_target_length[0].item()) <= 0:
        raise RuntimeError("Prediction network returned an empty target sequence.")

    # Linux ru_maxrss is KiB. This provides a reproducible capacity datapoint
    # for the public runner, not a prediction of laptop memory use.
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)

    report = {
        "status": "success",
        "checkpoint_sha256": observed_hash,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "nemo_version": getattr(nemo, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "device": "cpu",
        "restore_seconds": round(restore_seconds, 3),
        "synthetic_forward_seconds": round(forward_seconds, 3),
        "peak_rss_mb": peak_rss_mb,
        "model_class": EXPECTED_CLASS,
        "parameter_count": parameter_count,
        "sample_rate": sample_rate,
        "synthetic_duration_seconds": args.duration_seconds,
        "processed_shape": list(processed.shape),
        "encoded_shape": list(encoded.shape),
        "encoded_length": int(encoded_length[0].item()),
        "rnnt_logits_shape": list(rnnt_logits.shape),
        "rnnt_logits_finite": rnnt_finite,
        "ctc_logits_shape": list(ctc_logits.shape),
        "ctc_logits_finite": ctc_finite,
        "rnnt_joint_test_mode": "non_fused_inference_only",
        "rnnt_joint_original_fuse_loss_wer": original_fused_mode,
        "rnnt_joint_fuse_loss_wer_restored": bool(model.joint._fuse_loss_wer) == original_fused_mode,
        "synthetic_target_language": "hi",
        "synthetic_target_token_count": len(synthetic_target_ids),
        "tokenizer_language_count": len(languages),
        "tokenizer_languages": languages,
        "training_performed": False,
        "dataset_accessed": False,
        "real_audio_accessed": False,
        "transcripts_created": False,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))

    del model, waveform, processed, encoded, decoder_output, rnnt_logits, ctc_logits, targets
    gc.collect()


if __name__ == "__main__":
    main()
