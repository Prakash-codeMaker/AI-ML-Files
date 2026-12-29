# Third-party source and attribution

The model-wiring implementation in `sovereign_fast/indicconformer_model_onnx.py`
is vendored from AI4Bharat's IndicConformer model implementation, via the
repackaging repository:
https://github.com/hazardscarn/vyoma_hackathon/tree/main/asr_exports

The upstream source identifies the model-wiring file as copied from AI4Bharat.
SOVEREIGN applies a narrow runtime hardening change: explicit CPU-only Torch and
ONNX Runtime execution, immutable model snapshot selection in the wrapper, and
language-head asset checks. No model weights are stored in this repository and
no remote code is fetched or executed during model inference.

The checkpoint used in the four-language experiment is separately fetched from
the pinned public INT8 export:
`yashwork-byte/indic-conformer-600m-int8-onnx` at revision
`9c590ef62f537c30de47df62e525539938549f13`.

See `AI4BHARAT-LICENSE.txt` for the upstream MIT notice.
