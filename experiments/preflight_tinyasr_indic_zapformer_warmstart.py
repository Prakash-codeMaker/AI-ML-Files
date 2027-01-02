#!/usr/bin/env python3
"""Strict compatibility preflight for the pinned six-language Indic Zapformer.

The preflight does not train, alter, or publish weights. It reconstructs the
pinned upstream model from its own recipe and tokenizer, validates the
checkpoint vocabulary and language order, then requires a strict tensor load.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import torch


EXPECTED_LANGS = ("gu", "bn", "pa", "si", "or", "as")
EXPECTED_TOKENS = 3616
EXPECTED_SP_SIZE = 3584
EXPECTED_CHECKPOINT_SHA256 = "0e2d6a68ca6d34952ba386274ded85308a6514c9a0b5f9b2a12678d54898fbc6"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tinyasr-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tinyasr = args.tinyasr_root.resolve()
    checkpoint = args.checkpoint.resolve()
    model_config_path = args.model_config.resolve()
    tokenizer_dir = args.tokenizer_dir.resolve()
    recipe_path = tinyasr / "train" / "recipes" / "zapformer_c6.json"
    support_root = tinyasr / "train" / "support"
    recipe_root = tinyasr / "train" / "zapformer_v10"

    for path in (checkpoint, model_config_path, recipe_path,
                 tokenizer_dir / "tok_indic_e" / "tokenizer.model",
                 support_root / "v5tok.py", recipe_root / "train.py"):
        if not path.is_file():
            raise FileNotFoundError(path)

    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_sha256 != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            f"Pretrained checkpoint SHA-256 mismatch: {checkpoint_sha256}"
        )

    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    runtime = model_config["runtime_config"]
    text_config = model_config["text_config"]
    langs = tuple(text_config[f"lang.{i}"] for i in range(int(runtime["n_langs"])))
    if model_config.get("architecture") != "zapformer" or model_config.get("format") != "TZF7":
        raise RuntimeError("Unexpected upstream model format or architecture")
    if langs != EXPECTED_LANGS:
        raise RuntimeError(f"Unexpected checkpoint language order: {langs}")
    if int(runtime["shared"]) != EXPECTED_TOKENS or int(runtime["lang_size"]) != 0:
        raise RuntimeError("Checkpoint vocabulary metadata does not match the shared-vocabulary layout")

    from sentencepiece import SentencePieceProcessor
    sp = SentencePieceProcessor(model_file=str(tokenizer_dir / "tok_indic_e" / "tokenizer.model"))
    sp_size = int(sp.get_piece_size())
    if sp_size != EXPECTED_SP_SIZE:
        raise RuntimeError(f"Expected {EXPECTED_SP_SIZE} SentencePiece pieces, got {sp_size}")

    tokens_path = model_config_path.parent / "tokens.json"
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    if len(tokens) != EXPECTED_TOKENS:
        raise RuntimeError(f"Expected {EXPECTED_TOKENS} global token IDs, got {len(tokens)}")
    if tokens[0:4] != ["<blk>", "<sos/eos>", "<unk>", "▁"]:
        raise RuntimeError("Unexpected shared token prefix")

    # The pinned trainer reads this exact optional mask file. The HF runtime
    # config supplies the authoritative per-language character ownership map.
    own_map = {
        lang: str(text_config[f"lang.{i}.own"])
        for i, lang in enumerate(langs)
    }
    own_path = tokenizer_dir / "own.json"
    own_path.write_text(
        json.dumps(own_map, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    # v5tok's alias implementation requires the canonical base to be one of
    # LANGS. Reuse the exact shared Indic SentencePiece model in the Gujarati
    # slot and alias the remaining five language codes to that slot.
    shared_base = tokenizer_dir / "gu"
    shared_base.mkdir(parents=True, exist_ok=True)
    for filename in ("tokenizer.model", "tokenizer.vocab"):
        source = tokenizer_dir / "tok_indic_e" / filename
        if source.exists():
            shutil.copy2(source, shared_base / filename)

    alias = ",".join(f"{lang}:gu" for lang in langs if lang != "gu")
    os.environ.update({
        "TRAINING_ROOT": str(support_root),
        "V5_LANGS": ",".join(langs),
        "V5_TOK_DIR": str(tokenizer_dir),
        "V5_TOK_SIZE": str(EXPECTED_SP_SIZE),
        "V5_TOK_ALIAS": alias,
        "V5_OWN_PIECES": "gu",
        "V5_MIXED_SPLIT": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    })
    for path in (recipe_root, support_root, support_root / "tdt"):
        sys.path.insert(0, str(path))

    from v5tok import Tokenizer, LANGS
    if tuple(LANGS) != EXPECTED_LANGS:
        raise RuntimeError(f"Tokenizer imported an unexpected language order: {LANGS}")
    tokenizer = Tokenizer(str(tokenizer_dir))
    if tokenizer.vocab_size != EXPECTED_TOKENS or len(tokenizer.pieces) != EXPECTED_TOKENS:
        raise RuntimeError(
            f"Tokenizer vocabulary mismatch: {tokenizer.vocab_size=} {len(tokenizer.pieces)=}"
        )
    ranges = {lang: list(tokenizer.range(lang)) for lang in langs}
    if any(bounds != [32, EXPECTED_TOKENS] for bounds in ranges.values()):
        raise RuntimeError(f"Unexpected shared token ranges: {ranges}")
    probes = {
        "as": "অসমীয়া ভাষা",
        "bn": "বাংলা ভাষা",
        "or": "ଓଡ଼ିଆ ଭାଷା",
    }
    token_probe = {
        lang: len(tokenizer.encode(text, lang))
        for lang, text in probes.items()
    }
    if any(count <= 0 for count in token_probe.values()):
        raise RuntimeError(f"Tokenizer returned empty output on a supported script: {token_probe}")

    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    params = None
    import train as train_module
    params = train_module.get_params()
    params.update(vars(train_module.get_parser().parse_args([])))
    for key, value in recipe["args"].items():
        setattr(params, key.replace("-", "_"), value)
    for name in ("query_head_dim", "value_head_dim", "pos_head_dim"):
        setattr(params, name, str(getattr(params, name)))
    params.v5_tok_dir = str(tokenizer_dir)
    params.vocab_size = tokenizer.vocab_size
    params.blank_id = 0
    params.sos_id = params.eos_id = 1

    model = train_module.get_model(params).cpu()
    from torch import nn
    model.use_zapformer = bool(getattr(params, "use_zapformer", 0))
    model.zap_aux_loss_scale = float(getattr(params, "zap_aux_loss_scale", 0.05))
    model.lang_embed = nn.Embedding(16, int(str(params.encoder_dim).split(",")[0]))
    nn.init.zeros_(model.lang_embed.weight)
    if getattr(params, "lang_dec", 0):
        model.lang_dec = nn.Embedding(16, int(params.decoder_dim))
        nn.init.zeros_(model.lang_dec.weight)

    mask = torch.full((len(LANGS), tokenizer.vocab_size), -1.0e4)
    for row, lang in enumerate(LANGS):
        mask[row, :32] = 0.0
        for candidate in {"en", lang}:
            try:
                start, stop = tokenizer.range(candidate)
            except (ValueError, KeyError):
                continue
            mask[row, start:stop] = 0.0
        other_chars = set()
        for other_lang, chars in own_map.items():
            if other_lang != lang:
                other_chars.update(chars)
        forbidden = other_chars - set(own_map[lang])
        for token_id in range(32, tokenizer.vocab_size):
            if any(char in forbidden for char in tokenizer.pieces[token_id]):
                mask[row, token_id] = -1.0e4
    model.register_buffer("v5_mask_table", mask, persistent=False)

    from safetensors.torch import load_file
    state = load_file(str(checkpoint), device="cpu")
    # A strict load is the gate: no silent partial initialization or shape
    # mismatch is accepted for this original float32 checkpoint.
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Strict checkpoint load was not clean: {incompatible}")

    summary = {
        "status": "strict_compatibility_passed",
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": checkpoint_sha256,
        "architecture": model_config["architecture"],
        "format": model_config["format"],
        "model_languages_in_exact_order": list(langs),
        "fine_tune_target_languages": ["as", "bn", "or"],
        "tokenizer_model": str(shared_base / "tokenizer.model"),
        "source_tokenizer_model": str(tokenizer_dir / "tok_indic_e" / "tokenizer.model"),
        "sentencepiece_piece_count": sp_size,
        "global_token_count": tokenizer.vocab_size,
        "shared_token_ranges": ranges,
        "script_probe_token_counts": token_probe,
        "strict_tensor_load": True,
        "state_dict_tensor_count": len(state),
        "model_parameter_count": sum(p.numel() for p in model.parameters()),
        "encoder_dims": [int(x) for x in str(params.encoder_dim).split(",")],
        "encoder_layers": [int(x) for x in str(params.num_encoder_layers).split(",")],
        "publisher_test_split_accessed": False,
        "training_performed": False,
        "interpretation": "The published six-language Zapformer checkpoint matches its own pinned v10 training architecture and exact shared tokenizer; this preflight is not an ASR-quality result.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
