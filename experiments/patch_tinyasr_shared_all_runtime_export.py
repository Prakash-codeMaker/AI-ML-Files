#!/usr/bin/env python3
"""Patch the pinned Zapformer exporter to emit the shared-all TZF7 vocab layout.

Training stores one global token block shared by all six language IDs. The
runtime represents that exact tensor layout as shared=vocab_size, lang_size=0,
first_block_all=1. The stock exporter defaults to per-language token ranges,
which would be incompatible with this tied-vocabulary checkpoint.
"""
from __future__ import annotations

import argparse
from pathlib import Path


MARKER = "# SOVEREIGN_SHARED_ALL_RUNTIME_LAYOUT"
ANCHOR = '        "first_block_all": 0,\n    }'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    path = args.source
    source = path.read_text(encoding="utf-8")
    if MARKER in source:
        print({"status": "already_patched", "path": str(path)})
        return
    if ANCHOR not in source:
        raise SystemExit("Pinned Zapformer exporter config anchor not found; refusing to patch.")

    patch = ANCHOR + '''

    {MARKER}
    if os.environ.get("SOVEREIGN_RUNTIME_SHARED_ALL") == "1":
        shared_vocab = len(pieces)
        if int(sd["joiner.output_linear.weight"].shape[0]) != shared_vocab:
            raise RuntimeError(
                f"Shared tokenizer pieces ({shared_vocab}) do not match "
                f"joiner rows ({sd['joiner.output_linear.weight'].shape[0]})"
            )
        cfg["shared"] = shared_vocab
        cfg["lang_size"] = 0
        cfg["first_block_all"] = 1
'''
    patch = patch.replace("{MARKER}", MARKER)
    source = source.replace(ANCHOR, patch, 1)
    path.write_text(source, encoding="utf-8")
    print({"status": "patched", "path": str(path), "layout": "shared-all", "marker": MARKER})


if __name__ == "__main__":
    main()
