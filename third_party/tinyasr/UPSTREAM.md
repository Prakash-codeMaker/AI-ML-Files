# TinyASR upstream provenance

SOVEREIGN uses TinyASR as an optional, evaluation-only, third-party ASR challenger.

## Pinned sources

- Runtime source: [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)
- Runtime commit: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`
- Runtime C API: version 10, `include/tinyasr.h`
- Runtime licence at the pinned commit: Apache-2.0 (`Cargo.toml` and `LICENSE`)
- Weights: [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR)
- Weights snapshot: `fd84d0d9d53869464859e521b7e783ddae89f056`
- Model card licence at the pinned snapshot: Apache-2.0
- Model card training-data attribution: YODAS v3, CC-BY-3.0, as declared by the upstream card.

The upstream runtime licence was changed from GPL-3.0-or-later to Apache-2.0 shortly before this integration. This project pins a post-change source commit and the corresponding immutable model snapshot; do not substitute a moving `main` or `latest` reference without re-checking the upstream licence and notices.

## What is included here

- `sovereign_tinyasr_bridge.c` is a small SOVEREIGN-authored C wrapper around the official public TinyASR C API. It does not copy the recognition implementation.
- `sovereign_fast/tinyasr_capi.py` calls that wrapper through Python `ctypes`.
- The GitHub Actions job clones the exact runtime commit and downloads the exact weight snapshot at run time.
- Model packs and Silero VAD weights are not committed, redistributed, or included in the workflow artifact.
- The uploaded artifact contains aggregate numerical results only. No audio, reference transcripts, hypotheses, or per-clip predictions are uploaded.

## Pack selection for this benchmark

- `gu-bn-pa-si-or-as.tzf`: Assamese (`as`), Bengali (`bn`), and Odia (`or`) among its languages.
- `hi-mr-ur.tzf`: Hindi (`hi`) among its languages.
- `silero_vad.onnx`: shared VAD dependency.

TinyASR requires one explicit language code per recognition. The benchmark does not evaluate automatic language identification.

## Licence handling

Runtime source is cloned with its Apache-2.0 LICENSE and the model-card weights are fetched from the pinned Apache-2.0 model snapshot. The model card's YODAS v3 CC-BY-3.0 attribution remains recorded above. If model packs or compiled runtime binaries are redistributed in a future SOVEREIGN release, re-check all applicable upstream notices and satisfy the Apache attribution/NOTICE requirements. This integration itself does not redistribute the model weights or upstream runtime source.
