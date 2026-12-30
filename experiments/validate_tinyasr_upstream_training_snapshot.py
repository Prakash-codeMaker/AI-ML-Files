#!/usr/bin/env python3
"""Inspect the pinned TinyASR training-code snapshot without downloading weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "experiments/configs/sovereign_tinyasr_zapformer_micro_v0.json"
UPSTREAM_REPO = "TelegramMessenger/TinyASR"
ALLOW_PATTERNS = [
    "train/README.md",
    "train/recipes/zapformer_c6.json",
    "train/run.py",
    "train/prepare_cuts.py",
    "train/train_tokenizer.py",
    "train/export_tzf_zapformer.py",
    "train/finetune.sh",
    "train/requirements.txt",
    "train/zapformer_v10/**/*.py",
    "train/zapformer_v10/*.py",
    "train/support/**/*.py",
    "train/support/*.py",
    "train/support/tdt/**/*",
]
IGNORE_PATTERNS = [
    "*.safetensors", "*.pt", "*.pth", "*.onnx", "*.tzf", "*.tzf.gz",
    "*.bin", "*.gz", "*.wav", "*.flac", "*.mp3",
]
REQUIRED_FILES = (
    "train/README.md",
    "train/recipes/zapformer_c6.json",
    "train/run.py",
    "train/prepare_cuts.py",
    "train/train_tokenizer.py",
    "train/export_tzf_zapformer.py",
    "train/requirements.txt",
    "train/finetune.sh",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def json_structure(value: Any, depth: int = 0) -> Any:
    """Expose only the shape/key names of the public recipe, never large values."""
    if isinstance(value, dict):
        return {
            str(key): json_structure(child, depth + 1)
            for key, child in sorted(value.items(), key=lambda pair: str(pair[0]))
        } if depth < 4 else {"type": "object", "keys": sorted(str(key) for key in value)}
    if isinstance(value, list):
        return {
            "type": "array",
            "length": len(value),
            "item_shape": json_structure(value[0], depth + 1) if value else None,
        }
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if value is None:
        return "null"
    return "string"


def cli_flags(source: str) -> list[str]:
    """Collect long argparse options visible in the upstream source text."""
    pattern = r"add_argument\(\s*['\"](--[A-Za-z0-9_-]+)"
    return sorted(set(re.findall(pattern, source)))

def matched_context(source: str, terms: tuple[str, ...], radius: int = 1) -> list[str]:
    """Return deduplicated public source lines around selected entrypoint references."""
    lines = source.splitlines()
    selected: set[int] = set()
    for index, line in enumerate(lines):
        if any(term.lower() in line.lower() for term in terms):
            selected.update(range(max(0, index - radius), min(len(lines), index + radius + 1)))
    return [f"{index + 1}: {lines[index].rstrip()}" for index in sorted(selected)]



def validate_micro_recipe_overlay(
    config: dict[str, Any],
    c6_recipe: dict[str, Any],
    overlay_path: Path,
) -> dict[str, Any]:
    """Ensure Micro changes only intended encoder fields atop the pinned C6 recipe."""
    micro = json.loads(overlay_path.read_text(encoding="utf-8"))
    if micro.get("recipe") != c6_recipe.get("recipe") or micro.get("recipe") != "zapformer_v10":
        raise ValueError("Micro overlay must use the exact pinned C6 Zapformer v10 recipe entrypoint")
    if micro.get("env") != c6_recipe.get("env"):
        raise ValueError("Micro overlay must preserve the pinned C6 environment defaults")
    if micro.get("tokenizer_size") != c6_recipe.get("tokenizer_size"):
        raise ValueError("Micro overlay must preserve the pinned C6 tokenizer size")
    base_args = c6_recipe.get("args") or {}
    micro_args = micro.get("args") or {}
    if set(base_args) != set(micro_args):
        raise ValueError("Micro overlay must preserve the exact set of upstream C6 recipe argument keys")

    student = config["student"]
    stages = student["encoder_stages"]
    tdt = student["tdt"]
    expected_changed = {
        "num-encoder-layers": ",".join(str(x) for x in stages["blocks"]),
        "encoder-dim": ",".join(str(x) for x in stages["encoder_dims"]),
        "encoder-unmasked-dim": ",".join(str(x) for x in stages["unmasked_dims"]),
        "feedforward-dim": ",".join(str(x) for x in stages["feedforward_dims"]),
        "zap-feedforward-multiple": "4,4,4,4",
    }
    changed = sorted(key for key in base_args if base_args[key] != micro_args[key])
    if changed != sorted(expected_changed):
        raise ValueError(
            "Micro overlay may change only the five intended encoder fields; "
            f"observed changes: {changed}"
        )
    for key, value in expected_changed.items():
        if micro_args.get(key) != value:
            raise ValueError(f"Micro overlay {key} does not match the SOVEREIGN student config")
    tdt_mappings = {
        "tdt-durations": ",".join(str(x) for x in tdt["durations"]),
        "chunk-size": ",".join(str(x) for x in tdt["chunk_sizes"]),
        "left-context-frames": ",".join(str(x) for x in tdt["left_contexts"]),
    }
    for key, value in tdt_mappings.items():
        if micro_args.get(key) != value or base_args.get(key) != value:
            raise ValueError(f"Micro overlay {key} must preserve the C6 TDT setting and match student config")
    if micro.get("tokenizer_size") != student["tokenization"]["tokens_per_language"]:
        raise ValueError("Micro overlay tokenizer size must equal tokens_per_language")

    return {
        "status": "micro_overlay_matches_pinned_c6_template",
        "overlay_recipe": micro["recipe"],
        "changed_encoder_args": changed,
        "unchanged_c6_args_preserved": len(base_args) - len(changed),
        "tdt_args_preserved": sorted(tdt_mappings),
        "environment_preserved": True,
        "tokenizer_size": micro["tokenizer_size"],
        "init_checkpoint_required": False,
        "training_start_step": 0,
    }



def run_upstream_scratch_dry_run(
    run_script: Path,
    config_path: Path,
    *,
    work_root: Path,
) -> dict[str, Any]:
    """Exercise upstream run.py command construction for a scratch launch, no GPU."""
    work_root.mkdir(parents=True, exist_ok=True)
    exp_dir = work_root / "exp-empty"
    tok_dir = work_root / "tokenizer-placeholder"
    mix_json = work_root / "mix-placeholder.json"
    dev_cuts = work_root / "dev-placeholder.jsonl.gz"
    training_root = work_root / "training-root"
    icefall_root = work_root / "icefall-root"
    for path in (exp_dir, tok_dir, training_root, icefall_root):
        path.mkdir(parents=True, exist_ok=True)
    mix_json.write_text("{}\\n", encoding="utf-8")
    dev_cuts.write_text("", encoding="utf-8")

    argv = [
        sys.executable, str(run_script),
        "--training-root", str(training_root),
        "--icefall-root", str(icefall_root),
        "--config", str(config_path),
        "--exp-dir", str(exp_dir),
        "--tok-dir", str(tok_dir),
        "--mix", str(mix_json),
        "--dev", str(dev_cuts),
        "--langs", "as,bn,hi,or",
        "--gpus", "0",
        "--start-step", "0",
        "--end-step", "8",
        "--cooldown", "2",
        "--dry-run",
    ]
    completed = subprocess.run(
        argv,
        cwd=run_script.parent,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    command_text = completed.stdout.strip().splitlines()[-1]
    command = shlex.split(command_text)
    required_pairs = (
        ("--start-batch", "0"),
        ("--v5-max-steps", "8"),
        ("--v5-steps-per-epoch", "8"),
        ("--v5-tok-dir", str(tok_dir.resolve())),
        ("--v5-mix", str(mix_json.resolve())),
        ("--v5-valid", str(dev_cuts.resolve())),
    )
    for flag, value in required_pairs:
        try:
            index = command.index(flag)
        except ValueError as exc:
            raise ValueError(f"upstream dry-run command omitted {flag}") from exc
        if index + 1 >= len(command) or command[index + 1] != value:
            raise ValueError(f"upstream dry-run {flag} expected {value!r}")
    if "--v5-init" in command or "--init" in command:
        raise ValueError("scratch dry-run unexpectedly requested an initialization checkpoint")
    if "--max-duration" not in command:
        raise ValueError("upstream dry-run command omitted max-duration")
    return {
        "status": "upstream_run_py_scratch_dry_run_passed",
        "training_entrypoint": str(run_script.relative_to(run_script.parents[1])),
        "start_step": 0,
        "end_step": 8,
        "cooldown": 2,
        "init_checkpoint_used": False,
        "gpu_training_performed": False,
        "dry_run_command": command_text,
    }


def inspect(config_path: Path, output: Path | None = None) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    upstream = config["upstream"]
    revision = str(upstream["model_revision"])
    expected_source = str(upstream["source_reference"])
    if len(revision) < 40 or any(c not in "0123456789abcdef" for c in revision.lower()):
        raise ValueError("model_revision must be a full immutable 40+ character hex commit")
    if expected_source != "train/recipes/zapformer_c6.json":
        raise ValueError("SOVEREIGN config must reference upstream train/recipes/zapformer_c6.json")

    with tempfile.TemporaryDirectory(prefix="sovereign-tinyasr-upstream-") as tmp:
        snapshot_dir = Path(snapshot_download(
            repo_id=UPSTREAM_REPO,
            repo_type="model",
            revision=revision,
            allow_patterns=ALLOW_PATTERNS,
            ignore_patterns=IGNORE_PATTERNS,
            local_dir=tmp,
        ))
        missing = [
            name for name in REQUIRED_FILES
            if not (snapshot_dir / name).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Pinned upstream revision is missing required training files: "
                + ", ".join(missing)
            )
        readme = (snapshot_dir / "train/README.md").read_text(encoding="utf-8")
        recipe_path = snapshot_dir / expected_source
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        overlay_rel = str(config["upstream"]["training_recipe_overlay"])
        overlay_path = ROOT / overlay_rel
        overlay_summary = validate_micro_recipe_overlay(config, recipe, overlay_path)
        dry_run_summary = run_upstream_scratch_dry_run(
            snapshot_dir / "train/run.py",
            overlay_path,
            work_root=Path(tmp) / "micro-v0-dry-run",
        )
        run_text = (snapshot_dir / "train/run.py").read_text(encoding="utf-8")
        prepare_text = (snapshot_dir / "train/prepare_cuts.py").read_text(encoding="utf-8")
        tokenizer_text = (snapshot_dir / "train/train_tokenizer.py").read_text(encoding="utf-8")
        export_text = (snapshot_dir / "train/export_tzf_zapformer.py").read_text(encoding="utf-8")
        finetune_text = (snapshot_dir / "train/finetune.sh").read_text(encoding="utf-8")
        trainer_path = snapshot_dir / "train/zapformer_v10/train.py"
        if not trainer_path.is_file():
            raise FileNotFoundError("Pinned snapshot is missing train/zapformer_v10/train.py")
        trainer_text = trainer_path.read_text(encoding="utf-8")
        v5tok_path = snapshot_dir / "train/support/v5tok.py"
        if not v5tok_path.is_file():
            raise FileNotFoundError("Pinned snapshot is missing train/support/v5tok.py")
        v5tok_text = v5tok_path.read_text(encoding="utf-8")

        prepare_contract_terms = (
            "--input",
            "--lang",
            "--out-cuts",
            "--out-mix",
            "CutSet.from_cuts",
            "Recording.from_file",
            "row['text']",
        )
        missing_prepare_terms = [
            term for term in prepare_contract_terms if term not in prepare_text
        ]
        if missing_prepare_terms:
            raise ValueError(
                "Pinned prepare_cuts.py no longer matches the documented JSONL/Lhotse "
                "contract; missing: " + ", ".join(missing_prepare_terms)
            )
        audio_key_patterns = ("row['audio']", 'row["audio"]', "row.get('audio'", 'row.get("audio"')
        if not any(term in prepare_text for term in audio_key_patterns):
            raise ValueError("Pinned prepare_cuts.py does not read the documented audio field")

        quote = chr(34)
        v5tok_contract_terms = (
            'os.environ.get("V5_LANGS"',
            'os.environ.get("V5_TOK_SIZE"',
            'f"{d}/{b}/tokenizer.model"',
            "SHARED + k * SIZE + i",
            "TOKLANGS.index(BASE(lang))",
            "EOU, QOPEN, QCLOSE = 12, 13, 14",
            f"SPECIAL.index('{quote}')",
            f"endswith('{quote}')",
        )
        missing_v5tok_terms = [
            term for term in v5tok_contract_terms if term not in v5tok_text
        ]
        if missing_v5tok_terms:
            raise ValueError(
                "Pinned v5tok.py no longer matches the language-specific tokenizer "
                "block contract; missing: " + ", ".join(missing_v5tok_terms)
            )
        tokenizer_contract_terms = (
            "--text",
            "--output-dir",
            "--size",
            "SentencePieceTrainer.train",
            "model_type='bpe'",
            "normalization_rule_name='identity'",
            "byte_fallback=False",
            "split_digits=True",
            "user_defined_symbols=",
            f"'{quote}'",
        )
        missing_tokenizer_terms = [
            term for term in tokenizer_contract_terms if term not in tokenizer_text
        ]
        if missing_tokenizer_terms:
            raise ValueError(
                "Pinned train_tokenizer.py no longer matches the documented SentencePiece "
                "contract; missing: " + ", ".join(missing_tokenizer_terms)
            )
        required_readme_terms = ("CUDA", "torchaudio", "k2", "icefall", "--dry-run")
        missing_terms = [term for term in required_readme_terms if term not in readme]
        if missing_terms:
            raise ValueError(
                "Pinned upstream guide does not contain expected training prerequisites: "
                + ", ".join(missing_terms)
            )
        runner_tokenizer_contract = (
            "V5_LANGS=a.langs",
            "V5_TOK_DIR=str(a.tok_dir)",
            "V5_TOK_SIZE=str(config['tokenizer_size'])",
            "V5_OWN_PIECES=env.get('V5_OWN_PIECES', a.langs)",
        )
        missing_runner_terms = [
            term for term in runner_tokenizer_contract if term not in run_text
        ]
        if missing_runner_terms:
            raise ValueError(
                "Pinned run.py no longer wires the exact ordered language/tokenizer "
                "environment; missing: " + ", ".join(missing_runner_terms)
            )
        if "--dry-run" not in run_text and "dry_run" not in run_text:
            raise ValueError("Pinned upstream run.py does not expose dry-run behavior")
        source_files = sorted(
            path for path in snapshot_dir.rglob("*")
            if path.is_file() and (
                path.suffix in {".py", ".json", ".sh", ".txt", ".md", ".cu", ".cpp", ".h"}
            )
        )
        tdt_files = [
            path for path in source_files
            if "tdt" in path.as_posix().lower()
        ]
        zapformer_files = [
            path for path in source_files
            if "zapformer_v10" in path.as_posix().lower()
        ]
        if not tdt_files or not zapformer_files:
            raise FileNotFoundError("Pinned snapshot lacks Zapformer v10 or TDT source code")
        summary = {
            "status": "pinned_upstream_training_source_verified",
            "repository": UPSTREAM_REPO,
            "revision": revision,
            "recipe_path": expected_source,
            "recipe_top_level_keys": sorted(recipe.keys()),
            "recipe_entrypoint": recipe.get("recipe"),
            "micro_recipe_overlay_validation": overlay_summary,
            "upstream_scratch_dry_run": dry_run_summary,
            "recipe_structure": json_structure(recipe),
            "c6_recipe_args": recipe.get("args", {}),
            "c6_recipe_env": recipe.get("env", {}),
            "c6_tokenizer_size": recipe.get("tokenizer_size"),
            "entrypoint_context": {
                "train/finetune.sh": matched_context(finetune_text, ("run.py", "recipes/", "--training-root", "INIT_CKPT", "TOK_DIR", "MIX_JSON", "DEV_CUTS", "MODEL_LANGS", "GPUS"), radius=2),
                "train/run.py": matched_context(run_text, ("zapformer_c6", "recipes/", "load_recipe", "json.load", "--init", "--partial-init", "--config", "--dry-run", "a.dry_run", "V5_LANGS", "V5_TOK_SIZE", "V5_MAX_CUTS", "env", "a.langs", "subprocess", "print(", "command ="), radius=6),
                "train/prepare_cuts.py": matched_context(prepare_text, ("add_argument", "audio", "row['audio']", 'row["audio"]', "duration", "text", "lang", "CutSet", "Recording.from_file", "out_cuts", "out_mix"), radius=4),
                "train/train_tokenizer.py": matched_context(tokenizer_text, ("add_argument", "--text", "SentencePieceTrainer", "model_prefix", "vocab_size", "output_dir", "size", "normalization_rule_name", "byte_fallback", "split_digits"), radius=3),
                "train/zapformer_v10/train.py": matched_context(trainer_text, ("tokenizer", "tok_dir", "v5_tok_dir", "bpe_model", "sentencepiece", "SentencePiece", "vocab_size", "lang", "sp.encode"), radius=4),
                "train/support/v5tok.py": matched_context(v5tok_text, ("LANGS", "SentencePieceProcessor", "tokenizer.model", "encode(", "offset", "lang"), radius=5),
            },
            "data_pipeline_contract_observations": {
                "prepare_cuts_has_audio_field_reference": any(term in prepare_text for term in audio_key_patterns),
                "prepare_cuts_has_text_reference": "row['text']" in prepare_text or 'row["text"]' in prepare_text,
                "prepare_cuts_has_duration_reference": "duration" in prepare_text,
                "prepare_cuts_has_language_flag": "--lang" in prepare_text,
                "prepare_cuts_builds_lhotse_cutset": "CutSet.from_cuts" in prepare_text,
                "tokenizer_has_text_input_flag": "--text" in tokenizer_text,
                "tokenizer_has_output_dir_flag": "--output-dir" in tokenizer_text,
                "tokenizer_vocab_size_flag": "--size" in tokenizer_text,
                "tokenizer_uses_sentencepiece_trainer": "SentencePieceTrainer.train" in tokenizer_text,
                "tokenizer_identity_normalization": "normalization_rule_name='identity'" in tokenizer_text,
                "tokenizer_byte_fallback_disabled": "byte_fallback=False" in tokenizer_text,
                "tokenizer_split_digits": "split_digits=True" in tokenizer_text,
                "trainer_uses_language_aware_encoder": "sp.encode(t, l)" in trainer_text or "sp.encode(text, lang)" in trainer_text,
                "run_py_mentions_v5_langs": "V5_LANGS" in run_text,
                "run_py_mentions_v5_tok_size": "V5_TOK_SIZE" in run_text,
                "v5tok_exposes_language_list": 'os.environ.get("V5_LANGS"' in v5tok_text,
                "v5tok_reads_per_language_tokenizer_models": 'f"{d}/{b}/tokenizer.model"' in v5tok_text,
                "v5tok_builds_disjoint_global_language_blocks": "SHARED + k * SIZE + i" in v5tok_text,
                "v5tok_uses_reserved_eou_id_12": "EOU, QOPEN, QCLOSE = 12, 13, 14" in v5tok_text,
                "v5tok_maps_trailing_quote_to_eou": "endswith('" + '"' + "')" in v5tok_text,
                "v5tok_uses_sentencepiece": "SentencePieceProcessor" in v5tok_text,
                "runner_sets_v5_lang_order_from_cli": "V5_LANGS=a.langs" in run_text,
                "runner_sets_v5_tok_size_from_recipe": "V5_TOK_SIZE=str(config['tokenizer_size'])" in run_text,
                "runner_sets_v5_tok_dir": "V5_TOK_DIR=str(a.tok_dir)" in run_text,
            },
            "upstream_cli_flags": {
                "train/run.py": cli_flags(run_text),
                "train/prepare_cuts.py": cli_flags(prepare_text),
                "train/train_tokenizer.py": cli_flags(tokenizer_text),
                "train/export_tzf_zapformer.py": cli_flags(export_text),
            },
            "required_file_sha256": {
                name: sha256_file(snapshot_dir / name) for name in REQUIRED_FILES
            },
            "zapformer_python_source_files": len(zapformer_files),
            "tdt_source_files": len(tdt_files),
            "weights_downloaded": False,
            "speech_data_downloaded": False,
            "speaker_or_transcript_data_read": False,
            "gpu_training_performed": False,
            "note": (
                "This verifies the pinned source/recipe only. It does not train, "
                "fine-tune, download model weights, or claim an exported checkpoint."
            ),
        }
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.config, args.output), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
