# SOVEREIGN — SraVaani 1.5 Q8_0 GGUF CPU evaluation

Date: 2026-12-29

## Candidate

- Model conversion: `RamanaS25/sravaani-1.5-gguf`.
- Immutable model revision: `5cae75a8747d22c965dea4904f47139318612228`.
- File: `sravaani-1.5-Q8_0.gguf` (conversion card reports approximately 540 MB).
- Source model: `ARTPARK-IISc/SraVaani-1.5`.
- Runtime: `handy-computer/transcribe.cpp`, pinned to commit `fcdf11ce393741db1bf7a84c9d3b6d74c6684866` (0.6.0 API).
- Python binding: `transcribe-cpp` 0.6.0, installed from that exact source checkout with a locally built native shared library.
- Device policy: resolve an explicit `device_type == "cpu"` device and pass it to `transcribe_cpp.Model`; do not use automatic GPU selection.
- Quantization: GGUF Q8_0.
- License metadata: MIT on conversion and source model. Preserve ARTPARK-IISc attribution and the conversion attribution.

The benchmark downloads only the public community GGUF file at the pinned revision. It does not access the gated official model repository and does not accept gated access terms.

## Language coverage

The conversion's repository metadata declares these 22 scheduled-language codes: `as`, `bn`, `brx`, `doi`, `gu`, `hi`, `kn`, `ks`, `kok`, `mai`, `ml`, `mni`, `mr`, `ne`, `or`, `pa`, `sa`, `sat`, `sd`, `ta`, `te`, `ur`. It also declares English (`en`). The current FLEURS comparison therefore tests all four SOVEREIGN target languages—Assamese, Bengali, Hindi, and Odia—through the model's automatic language detection.

Metadata tags are not proof of equal performance across languages. This run is only a four-language validation comparison, not a full 22-language validation.

## Runtime and benchmark protocol

- Dataset: `google/fleurs`, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Split: validation only. Publisher TEST is never loaded.
- Sampling: 30 deterministic clips per language, 120 total, shared by SraVaani and Pravega beam.
- Audio: mono float32 PCM at 16 kHz.
- Runtime: C++ inference library compiled from the pinned commit with CPU-only CMake options; model device explicitly selected as CPU; four threads.
- Metrics: per-language WER/CER, micro and macro WER/CER, mean/p50/p90 latency, real-time factor, and paired sentence-group bootstrap against Pravega beam.
- Provenance: the workflow records the model file's actual SHA-256, runtime version and commit, selected backend, and thread count in `summary.json`.
- Uncertainty: FLEURS rows do not expose reliable speaker IDs. Bootstrap groups are sentence IDs, not speakers. This is not a speaker-disjoint benchmark.

## Conversion-card observations — not SOVEREIGN results

The conversion card describes a small 24-clip FLEURS development smoke test using Hindi, English, Tamil, and Bengali. It reports the Q8_0 output matching the original model's aggregate WER on that smoke sample. This is too small to establish general parity or performance across all languages.

The card also documents limitations: no punctuation/capitalization; Urdu and Kashmiri may be rendered in Devanagari in this port; and audio longer than roughly 20 seconds can use local attention and may differ from the original implementation. These limitations must be included when judging results.

## Promotion gate

1. Verify the CMake build, binding import, CPU backend selection, pinned model download and native inference all succeed in Actions.
2. Review every target language's WER/CER and paired bootstrap interval against Pravega beam.
3. Check latency, RTF, model size and runtime memory before recommending the Q8_0 conversion for CPU devices.
4. Test natural conversational/code-switched speech and longer audio separately before making broader product claims.
5. Run a larger speaker-safe, consented, rights-cleared evaluation before promoting this candidate beyond research status.

## Sources

- Public GGUF conversion: https://huggingface.co/RamanaS25/sravaani-1.5-gguf
- Official SraVaani 1.5 model: https://huggingface.co/ARTPARK-IISc/SraVaani-1.5
- transcribe.cpp source: https://github.com/handy-computer/transcribe.cpp/tree/fcdf11ce393741db1bf7a84c9d3b6d74c6684866
- transcribe.cpp Python binding documentation: https://github.com/handy-computer/transcribe.cpp/blob/fcdf11ce393741db1bf7a84c9d3b6d74c6684866/bindings/python/README.md
