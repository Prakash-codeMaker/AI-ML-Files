# Third-party notices

## TinyASR native runtime

- Project: https://github.com/dkaraush/tinyasr
- Pinned source commit: c2e03f26442ab2e4b9e14c3919a85eede2f86d84
- Runtime API: TinyASR C API v10
- Licence: Apache License 2.0; the upstream runtime LICENSE is included in licenses/TINYASR_RUNTIME_LICENSE.txt.
- The shared library is built from the pinned source plus the SOVEREIGN bridge in third_party/tinyasr/sovereign_tinyasr_bridge.c.

## TinyASR model weights

- Model repository: https://huggingface.co/TelegramMessenger/TinyASR
- Pinned model snapshot: 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239
- Licence declared by the pinned model card: Apache License 2.0; the upstream LICENSE is included in licenses/TINYASR_WEIGHTS_LICENSE.txt.
- Model-card training-data attribution: YODAS v3, CC BY 3.0, as declared by the upstream model card. See licenses/TINYASR_MODEL_CARD.md.

Keep these notices with the runtime and weight files when copying or redistributing this bundle. Review the complete included licence texts before downstream redistribution.

## SOVEREIGN language wrapper

The seven exposed language routes map to the upstream model packs as documented in `README.md`. The SOVEREIGN wrapper does not own or claim authorship of upstream model weights. Preserve the complete upstream license and model-card attribution files in every redistribution.
