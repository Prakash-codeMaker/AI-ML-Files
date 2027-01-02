# Silero VAD asset provenance

SOVEREIGN's pinned TinyASR model snapshot includes `models/silero_vad.onnx.gz`.
The immutable TinyASR model revision used by this project is
`0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`.

The TinyASR model card explicitly states that its voice-activity detector uses
Silero VAD under the MIT license:
https://huggingface.co/TelegramMessenger/TinyASR

The MIT license text in this directory is copied from the upstream
`snakers4/silero-vad` repository at commit
`caddb3b7ce1dee88a14d5621a0e9a8fdeb2c2c48`:
https://github.com/snakers4/silero-vad/commit/caddb3b7ce1dee88a14d5621a0e9a8fdeb2c2c48

The TinyASR model card does not identify the exact Silero VAD source revision
used to produce the embedded ONNX file. We therefore do not claim that the
embedded ONNX file was built from the pinned license-introduction commit.
Instead, the actual model bytes are pinned by SHA-256:
- Compressed asset: `silero_vad.onnx.gz`
- SHA-256 (compressed): `4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13`
- SHA-256 (decompressed ONNX): `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`

The separate MIT notice must accompany the ONNX asset in any SOVEREIGN
runtime bundle redistribution.
