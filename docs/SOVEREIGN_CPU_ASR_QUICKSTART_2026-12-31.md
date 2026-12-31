# SOVEREIGN CPU ASR bundle — build and quality boundary

Target: Linux x86_64 CPU, no GPU. Four explicitly selected languages: Assamese, Bengali, Hindi and Odia.

The package is intentionally based on the already-quantized upstream TinyASR INT4 runtime, not the experimental SOVEREIGN Micro-v0 checkpoint. It pins the TinyASR native runtime at c2e03f26442ab2e4b9e14c3919a85eede2f86d84 and weights at 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239. Assamese/Bengali/Odia use gu-bn-pa-si-or-as; Hindi uses the distinct hi-mr-ur pack. Language is supplied explicitly.

## Offline invocation

\`\`\`bash
python -m pip install -r requirements.txt
python run_sov_cpu_asr.py --audio sample.wav --language hi
\`\`\`

The prebuilt archive contains a Linux x86_64 shared library, both compressed model packs, Silero VAD, a Python C-API wrapper, a command-line launcher, checksums and upstream licence/attribution files. FFmpeg is needed to decode/resample input to 16 kHz mono. The first recognition expands compressed files locally; no network request is made during recognition.

## Validation

CI builds the native C API library from pinned source, verifies pack hashes, unpacks each weight and runs the native loader/transcription path for every supported language against synthetic silence. This confirms that the artefact loads and dispatches on CPU. It is not an ASR accuracy benchmark and synthetic output is not counted as accuracy evidence.

The separate real-audio project benchmark ran on 120 FLEURS validation clips (30 per language): TinyASR INT4 macro WER/CER 17.53% / 5.98%; IndicConformer INT8 CTC 19.91% / 6.93%; Pravega beam 20.75% / 6.81%. This read-speech sample is small; the paired WER interval against IndicConformer includes zero, and Hindi was a relative weakness. Do not claim universal or statistically conclusive superiority.

The SOVEREIGN Micro-v0 student remains separate. Its current retained TDT checkpoint has eight CPU optimizer updates only, and native TDT decoding still needs successful end-to-end quality evaluation. It is not a release model.
