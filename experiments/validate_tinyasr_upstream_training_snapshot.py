#!/usr/bin/env python3
"""Inspect the pinned TinyASR training-code snapshot without downloading weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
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
        run_text = (snapshot_dir / "train/run.py").read_text(encoding="utf-8")
        prepare_text = (snapshot_dir / "train/prepare_cuts.py").read_text(encoding="utf-8")
        tokenizer_text = (snapshot_dir / "train/train_tokenizer.py").read_text(encoding="utf-8")
        export_text = (snapshot_dir / "train/export_tzf_zapformer.py").read_text(encoding="utf-8")
        finetune_text = (snapshot_dir / "train/finetune.sh").read_text(encoding="utf-8")
        required_readme_terms = ("CUDA", "torchaudio", "k2", "icefall", "--dry-run")
        missing_terms = [term for term in required_readme_terms if term not in readme]
        if missing_terms:
            raise ValueError(
                "Pinned upstream guide does not contain expected training prerequisites: "
                + ", ".join(missing_terms)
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
            "recipe_structure": json_structure(recipe),
            "c6_recipe_args": recipe.get("args", {}),
            "c6_recipe_env": recipe.get("env", {}),
            "c6_tokenizer_size": recipe.get("tokenizer_size"),
            "entrypoint_context": {
                "train/finetune.sh": matched_context(finetune_text, ("run.py", "recipes/", "--training-root", "INIT_CKPT", "TOK_DIR", "MIX_JSON", "DEV_CUTS", "MODEL_LANGS", "GPUS"), radius=2),
                "train/run.py": matched_context(run_text, ("zapformer_c6", "recipes/", "load_recipe", "json.load", "--init", "--partial-init", "--config", "--dry-run"), radius=2),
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
