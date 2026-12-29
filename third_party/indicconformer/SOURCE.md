# Third-party source and attribution

The model-wiring implementation in `sovereign_fast/indicconformer_model_onnx.py`
is vendored from AI4Bharat's IndicConformer model implementation, via the
repackaging repository
https://github.com/hazardscarn/vyoma_hackathon/tree/main/asr_exports
whose source identifies the file as copied unmodified from AI4Bharat. Only the
loader/model-wiring code is included here; no model weights are stored in this
repository.

The checkpoint used for evaluation is separately fetched from the pinned
Hugging Face revision listed in
`docs/INDICCONFORMER_INT8_FLEURS_BENCHMARK_2026-12-29.md`.

See `AI4BHARAT-LICENSE.txt` for the upstream MIT notice.
