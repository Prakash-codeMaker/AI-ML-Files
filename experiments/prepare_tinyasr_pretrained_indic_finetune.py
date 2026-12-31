#!/usr/bin/env python3
"""Prepare the exact pretrained TinyASR Indic tokenizer and a CPU fine-tune recipe.

The upstream gu-bn-pa-si-or-as checkpoint has one shared Indic SentencePiece
model. This helper preserves the exact six-language order and aliases every
language to that single tokenizer block so the training vocabulary matches
the 3,616-class pretrained checkpoint exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

EXPECTED_LANGS = ("gu", "bn", "pa", "si", "or", "as")
EXPECTED_CHECKPOINT_SHA256 = "0e2d6a68ca6d34952ba386274ded85308a6514c9a0b5f9b2a12678d54898fbc6"
EXPECTED_VOCAB = 3616
SHARED_IDS = 32
TOKENIZER_BASE = "indic"
TOKENIZER_ALIAS = "gu:indic,bn:indic,pa:indic,si:indic,or:indic,as:indic"
TARGET_TRAIN_LANGS = ("as", "bn", "or")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tinyasr-root", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--recipe-out", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()

    tinyasr_root = args.tinyasr_root.resolve()
    checkpoint_dir = args.checkpoint_dir.resolve()
    tokenizer_dir = args.tokenizer_dir.resolve()
    data_dir = args.data_dir.resolve()
    checkpoint_path = checkpoint_dir / "model.safetensors"
    config_path = checkpoint_dir / "config.json"
    sentencepiece_path = checkpoint_dir / "tokenizer" / "tok_indic_e" / "tokenizer.model"
    vocab_path = checkpoint_dir / "tokenizer" / "tok_indic_e" / "tokenizer.vocab"
    for required in (checkpoint_path, config_path, sentencepiece_path, vocab_path):
        if not required.is_file():
            raise FileNotFoundError(required)

    checkpoint_sha = sha256(checkpoint_path)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"Pretrained checkpoint SHA-256 mismatch: {checkpoint_sha}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    runtime = config.get("runtime_config") or {}
    text_config = config.get("text_config") or {}
    if config.get("architecture") != "zapformer":
        raise ValueError("Expected the original pretrained Zapformer checkpoint")
    if int(runtime.get("shared", -1)) != EXPECTED_VOCAB or int(runtime.get("lang_size", -1)) != 0:
        raise ValueError("Unexpected pretrained shared vocabulary layout")
    n_langs = int(runtime.get("n_langs", 0))
    languages = tuple(text_config.get(f"lang.{i}") for i in range(n_langs))
    if languages != EXPECTED_LANGS:
        raise ValueError(f"Checkpoint language order mismatch: {languages}")

    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("sentencepiece is required to validate the upstream tokenizer") from exc
    sentencepiece = spm.SentencePieceProcessor(model_file=str(sentencepiece_path))
    tokenizer_size = int(sentencepiece.get_piece_size())
    if SHARED_IDS + tokenizer_size != EXPECTED_VOCAB:
        raise ValueError(
            f"Tokenizer/checkpoint vocabulary mismatch: {SHARED_IDS}+{tokenizer_size} != {EXPECTED_VOCAB}"
        )

    indic_dir = tokenizer_dir / TOKENIZER_BASE
    indic_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sentencepiece_path, indic_dir / "tokenizer.model")
    shutil.copy2(vocab_path, indic_dir / "tokenizer.vocab")

    own_map = {}
    for i, language in enumerate(languages):
        own_key = f"lang.{i}.own"
        own_chars = text_config.get(own_key)
        if not isinstance(own_chars, str) or not own_chars:
            raise ValueError(f"Missing pretrained per-language character mask: {own_key}")
        own_map[language] = own_chars
    (tokenizer_dir / "own.json").write_text(
        json.dumps(own_map, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    recipe_source = tinyasr_root / "train" / "recipes" / "zapformer_c6.json"
    recipe = json.loads(recipe_source.read_text(encoding="utf-8"))
    args_json = dict(recipe.get("args") or {})
    expected_arch = {
        "num-encoder-layers": "3,4,12,4",
        "encoder-dim": "256,384,512,384",
        "encoder-unmasked-dim": "256,384,512,384",
        "feedforward-dim": "1024,1536,1536,1536",
        "downsampling-factor": "1,2,4,2",
        "num-heads": "4,4,4,4",
        "cnn-module-kernel": "31,31,0,31",
    }
    for key, expected in expected_arch.items():
        if args_json.get(key) != expected:
            raise ValueError(f"Upstream Zapformer recipe mismatch for {key}: {args_json.get(key)!r}")

    # Only CPU-safe execution knobs differ from the pinned upstream recipe.
    args_json.update({
        "average-period": 2,
        "use-bf16": 0,
        "num-workers": 1,
        "zap-compile-enc": 0,
        "v9-manual-gc": 0,
        "v9-rank-shard": 0,
        "use-transducer": 1,
        "use-ctc": 0,
        "use-attention-decoder": 0,
    })
    env = dict(recipe.get("env") or {})
    env.update({
        "V5_TOK_ALIAS": TOKENIZER_ALIAS,
        "V5_OWN_PIECES": TOKENIZER_BASE,
        "V5_MIXED_SPLIT": "1",
        "V5_MAX_CUTS": str(env.get("V5_MAX_CUTS", "320")),
    })
    prepared = {
        "recipe": recipe["recipe"],
        "tokenizer_size": tokenizer_size,
        "env": env,
        "args": args_json,
        "pretrained_initialization": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha,
            "architecture": config["architecture"],
            "model_languages_in_exact_order": list(languages),
            "shared_vocabulary_size": EXPECTED_VOCAB,
            "sentencepiece_piece_count": tokenizer_size,
            "tokenizer_base": TOKENIZER_BASE,
            "tokenizer_alias": TOKENIZER_ALIAS,
            "own_pieces": TOKENIZER_BASE,
            "tokenizer_model_sha256": sha256(sentencepiece_path),
            "own_json_sha256": sha256(tokenizer_dir / "own.json"),
            "fine_tune_languages_with_FLEURS": list(TARGET_TRAIN_LANGS),
        },
    }
    args.recipe_out.parent.mkdir(parents=True, exist_ok=True)
    args.recipe_out.write_text(
        json.dumps(prepared, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Import the exact upstream tokenizer only after restoring its expected env.
    os.environ.update({
        "V5_LANGS": ",".join(languages),
        "V5_TOK_DIR": str(tokenizer_dir),
        "V5_TOK_SIZE": str(tokenizer_size),
        "V5_TOK_ALIAS": TOKENIZER_ALIAS,
        "V5_OWN_PIECES": TOKENIZER_BASE,
        "V5_MIXED_SPLIT": "1",
    })
    support_root = tinyasr_root / "train" / "support"
    sys.path.insert(0, str(support_root))
    from v5tok import LANGS, TOKLANGS, Tokenizer  # noqa: E402

    tokenizer = Tokenizer(str(tokenizer_dir))
    if tuple(LANGS) != EXPECTED_LANGS:
        raise ValueError(f"v5tok language order mismatch: {tuple(LANGS)}")
    if tuple(TOKLANGS) != (TOKENIZER_BASE,):
        raise ValueError(f"Expected a single shared tokenizer block: {TOKLANGS}")
    if tokenizer.vocab_size != EXPECTED_VOCAB:
        raise ValueError(
            f"v5tok produced vocabulary {tokenizer.vocab_size}, expected {EXPECTED_VOCAB}"
        )

    samples = {}
    for language in TARGET_TRAIN_LANGS:
        filename = {
            "as": "train_assamese.jsonl",
            "bn": "train_bengali.jsonl",
            "or": "train_odia.jsonl",
        }[language]
        manifest = data_dir / "tinyasr" / filename
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        row = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
        ids = tokenizer.encode(row["text"], language)
        if not ids or any(token_id < 0 or token_id >= EXPECTED_VOCAB for token_id in ids):
            raise ValueError(f"Pretrained tokenizer failed the {language} sample contract")
        samples[language] = {
            "sample_tokens": len(ids),
            "unknown_tokens": sum(token_id == 2 for token_id in ids),
        }

    summary = {
        "status": "pretrained_indic_tokenizer_validated",
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "architecture": config["architecture"],
        "model_languages_in_exact_order": list(languages),
        "target_finetune_languages": list(TARGET_TRAIN_LANGS),
        "tokenizer_size": tokenizer_size,
        "shared_vocabulary_size": tokenizer.vocab_size,
        "tokenizer_alias": TOKENIZER_ALIAS,
        "own_json_languages": list(own_map),
        "sample_tokenization": samples,
        "publisher_test_split_accessed": False,
        "interpretation": "Original pretrained six-language weights and original shared tokenizer aligned; CPU fine-tuning can now be tested without changing token IDs.",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
