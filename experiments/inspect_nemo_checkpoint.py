#!/usr/bin/env python3
"""Inspect a public NeMo .nemo archive without loading model weights or audio."""
from __future__ import annotations
import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any

MAX_CONFIG_BYTES = 4 * 1024 * 1024

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def _find_first(value: Any, keys: set[str]) -> Any:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in keys and item is not None:
                return item
        for item in value.values():
            found = _find_first(item, keys)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = _find_first(item, keys)
            if found is not None:
                return found
    return None

def inspect_checkpoint(checkpoint: Path) -> dict[str, Any]:
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if checkpoint.stat().st_size <= 0:
        raise ValueError("checkpoint file is empty")
    try:
        archive = tarfile.open(checkpoint, mode="r:*")
    except (tarfile.TarError, OSError) as exc:
        raise ValueError("checkpoint is not a readable NeMo tar archive") from exc
    with archive:
        members = [m for m in archive.getmembers() if m.isfile()]
        configs = [m for m in members if Path(m.name).name == "model_config.yaml"]
        weights = [m for m in members if Path(m.name).name in {"model_weights.ckpt", "model_weights.pt"} or Path(m.name).name.endswith(".ckpt")]
        if not configs:
            raise ValueError("NeMo archive has no model_config.yaml")
        if not weights:
            raise ValueError("NeMo archive has no model weight checkpoint")
        config_member = min(configs, key=lambda m: len(m.name))
        if config_member.size > MAX_CONFIG_BYTES:
            raise ValueError("model_config.yaml exceeds the safe inspection size limit")
        stream = archive.extractfile(config_member)
        if stream is None:
            raise ValueError("model_config.yaml could not be read")
        raw_config = stream.read(MAX_CONFIG_BYTES + 1)
        if len(raw_config) > MAX_CONFIG_BYTES:
            raise ValueError("model_config.yaml exceeds the safe inspection size limit")
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Install PyYAML: pip install pyyaml") from exc
    try:
        config = yaml.safe_load(raw_config.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"model_config.yaml is not valid UTF-8 YAML: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("model_config.yaml top-level structure must be a mapping")
    model = config.get("model", config)
    if not isinstance(model, dict):
        model = config
    encoder = model.get("encoder", {}) if isinstance(model.get("encoder", {}), dict) else {}
    decoder = model.get("decoder", {}) if isinstance(model.get("decoder", {}), dict) else {}
    prednet = decoder.get("prednet", {}) if isinstance(decoder.get("prednet", {}), dict) else {}
    joint = model.get("joint", {}) if isinstance(model.get("joint", {}), dict) else {}
    jointnet = joint.get("jointnet", {}) if isinstance(joint.get("jointnet", {}), dict) else {}
    ctc = model.get("aux_ctc", {}) if isinstance(model.get("aux_ctc", {}), dict) else {}
    ctc_decoder = ctc.get("decoder", {}) if isinstance(ctc.get("decoder", {}), dict) else {}
    tokenizer = model.get("tokenizer", {}) if isinstance(model.get("tokenizer", {}), dict) else {}
    tokenizer_langs = tokenizer.get("langs", {}) if isinstance(tokenizer.get("langs", {}), dict) else {}
    tokenizer_details = {}
    for language, details in sorted(tokenizer_langs.items()):
        details = details if isinstance(details, dict) else {}
        configured_dir = details.get("dir")
        tokenizer_details[str(language)] = {
            "type": details.get("type"),
            "asset_dir_name": Path(str(configured_dir)).name if configured_dir else None,
        }
    preprocessor = model.get("preprocessor", {}) if isinstance(model.get("preprocessor", {}), dict) else {}
    optim = model.get("optim", {}) if isinstance(model.get("optim", {}), dict) else {}
    labels = model.get("labels")
    if isinstance(labels, (list, tuple, dict)):
        label_count = len(labels)
    else:
        label_count = None
    return {
        "inspection_schema_version": 2,
        "checkpoint_file": checkpoint.name,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": sha256_file(checkpoint),
        "archive_members": len(members),
        "model_config_member": config_member.name,
        "weight_members": [{"name": m.name, "bytes": m.size} for m in weights],
        "archive_assets": [
            {"name": m.name, "bytes": m.size}
            for m in members if m is not config_member and m not in weights
        ],
        "model_target": _find_first(config, {"target", "_target_"}),
        "model_name": config.get("name"),
        "encoder": {
            "target": encoder.get("_target_"), "layers": encoder.get("n_layers"),
            "dimension": encoder.get("d_model"), "subsampling": encoder.get("subsampling"),
            "subsampling_factor": encoder.get("subsampling_factor"), "heads": encoder.get("n_heads"),
        },
        "preprocessor": {
            "target": preprocessor.get("_target_"), "sample_rate": preprocessor.get("sample_rate"),
            "features": preprocessor.get("features"), "n_fft": preprocessor.get("n_fft"),
            "window_size": preprocessor.get("window_size"), "window_stride": preprocessor.get("window_stride"),
            "normalize": preprocessor.get("normalize"), "dither": preprocessor.get("dither"),
        },
        "decoder": {
            "target": decoder.get("_target_"), "multisoftmax": decoder.get("multisoftmax"),
            "prednet": {
                "hidden": prednet.get("pred_hidden"),
                "layers": prednet.get("pred_rnn_layers"),
            },
        },
        "joint": {
            "target": joint.get("_target_"), "multilingual": joint.get("multilingual"),
            "language_keys": joint.get("language_keys"),
            "jointnet": {"hidden": jointnet.get("joint_hidden"), "activation": jointnet.get("activation")},
        },
        "aux_ctc": {
            "loss_weight": ctc.get("ctc_loss_weight"), "decoder_target": ctc_decoder.get("_target_"),
            "multisoftmax": ctc_decoder.get("multisoftmax"), "vocabulary_count": label_count,
        },
        "tokenizer": {
            "type": tokenizer.get("type"),
            "languages": sorted(str(lang) for lang in tokenizer_langs),
            "language_tokenizers": tokenizer_details,
        },
        "optimizer": {"name": optim.get("name")},
        "top_level_config_keys": sorted(str(k) for k in config.keys()),
        "inspection_scope": "container metadata only; no model weights loaded, no inference, no training, no audio",
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect_checkpoint(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
