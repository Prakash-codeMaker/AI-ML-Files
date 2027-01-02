# Third-party notices

This file accompanies the SOVEREIGN CPU ASR preview bundle. Keep it and the
corresponding license texts in `licenses/` when copying or redistributing
the bundle.

## SOVEREIGN runtime code

The original SOVEREIGN runtime files listed in the accompanying
`licenses/SOVEREIGN_CODE_LICENSE.txt` are licensed under Apache License 2.0.
That scoped license does not cover the entire `AI-ML-Files` repository and
does not override third-party licenses.

## TinyASR native runtime

- Project: https://github.com/dkaraush/tinyasr
- Pinned source commit: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`
- Runtime API: TinyASR C API v10
- Licence: Apache License 2.0; the upstream runtime LICENSE is included in
  `licenses/TINYASR_RUNTIME_LICENSE.txt`.
- The shared library is built from the pinned source plus the SOVEREIGN bridge
  in `third_party/tinyasr/sovereign_tinyasr_bridge.c`.

## TinyASR model weights

- Model repository: https://huggingface.co/TelegramMessenger/TinyASR
- Pinned model snapshot: `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`
- Licence declared by the pinned model card: Apache License 2.0; the upstream
  LICENSE is included in `licenses/TINYASR_WEIGHTS_LICENSE.txt`.
- Model-card training-data attribution: YODAS v3, CC BY 3.0, as declared by
  the upstream model card. See `licenses/TINYASR_MODEL_CARD.md`.

## Silero voice activity detector

- The pinned TinyASR model card states that its bundled VAD uses Silero VAD
  under the MIT license.
- The ONNX VAD asset is included inside the pinned TinyASR model snapshot and
  is hash-checked by the build.
- The Silero MIT license text is included in
  `licenses/SILERO_VAD_LICENSE.txt`; source and asset hashes are documented
  in `licenses/SILERO_VAD_SOURCE.md` in this bundle.
- The exact upstream Silero model revision embedded in the TinyASR snapshot
  is not identified by the TinyASR model card. The project pins the actual
  ONNX bytes by SHA-256 rather than guessing that revision.

Preserve all license texts, model-card attribution and this notice in every
redistribution. Review the complete license texts and applicable model/data
terms before downstream use.
