# SOVEREIGN research decision — 29 December 2026

## Measured SOVEREIGN evidence (FLEURS validation only)

The current CPU pilot PR records:
- Pravega greedy versus four-hypothesis beam + 5-gram LM + LODR: 360 exact waveform-matched clips across 12 languages; micro-WER 24.11% to 20.21%, micro-CER 9.82% to 8.42%, median latency 1.61s to 2.28s. Paired bootstrap intervals favour beam on both errors in this development sample.
- SraVaani INT8 versus Pravega beam+LM: 240 matched clips across eight shared languages; SraVaani 24.84% WER / 16.33% CER at 0.927s median latency; Pravega 20.19% / 8.85% at 2.371s. This is a latency/accuracy trade-off, not a default quality win.
- Generic Whisper Tiny INT8 on 90 matched Assamese/Gujarati/Urdu clips: 125.01% WER / 125.84% CER versus Pravega 23.02% / 8.60%. Reject as a replacement.
- Whisper Base comparison is a separate active experiment; do not infer its outcome before inspecting its artifact.

These are FLEURS validation development results. Pravega's beam-LM weights were tuned on FLEURS validation; keep the test split sealed.

## Why the next experiment is a selective cascade

Run SraVaani first. Estimate whether Pravega beam+LM is likely to reduce the chosen error objective, then invoke Pravega only when predicted risk crosses a threshold. The estimator uses only SraVaani token-confidence summaries, waveform-quality diagnostics, duration and language. It excludes Pravega transcript text, confidence and disagreement, so escalation can be decided after the first pass. Reference-derived edit counts are development labels only.

WER and CER are separate objectives. The implementation outputs out-of-fold probabilities, speaker-grouped folds where IDs exist, Brier score, ECE, fallback rate, per-language scores, sequential latency estimates, and paired speaker/clip-bootstrap deltas against both single-model baselines. Threshold sweeps on OOF development predictions are descriptive; select and lock a threshold on DEV, then validate once on untouched TEST.

The dedicated GitHub Actions workflow downloads a completed prediction artifact and analyses it without running the ASR models again.

## Research findings to use correctly

### SraVaani 1.5

Project Vaani's December 2026 release describes a 458M FastConformer, 67 languages/dialects, all 22 scheduled Indian languages, code-switch handling and approximately 39,000 transcribed training hours. Its publisher reports 20.1% mean WER across 18 languages/nine test sets, compared with 20.9% for Sarvam Saaras v4 and 35.7% for Gemini 3.5 Transcribe; it states differences below one point are within noise. This is publisher evidence, not SOVEREIGN evidence. The official HF model card is gated; MIT model metadata does not automatically relicense every data component. The public Sherpa-ONNX conversion used by SOVEREIGN is third-party and declares eight languages.

Sources:
- https://vaani.iisc.ac.in/models/sravaani-1.5
- https://huggingface.co/ARTPARK-IISc/SraVaani-1.5
- https://huggingface.co/blackorbs/sravaani-1.5-sherpa-onnx

### IndicConformer and IndicVoices

The November 2026 AACL-IJCNLP Student Research Workshop paper evaluates eight systems on speaker-disjoint IndicVoices for Assamese, Bengali, Hindi and Odia. It reports zero-shot IndicConformer-600M as strongest overall, with the lowest per-language WER and CER in all four. This is an in-domain reference, not a matched FLEURS comparison.

Do not confuse the paper's IndicVoices dataset with IndicVoices-R, a separate enhanced corpus initially presented for TTS. The Hub ai4bharat/IndicVoices card describes 23.7K total hours across 22 languages and 51K speakers, with 11.2K transcribed hours in its 23-Dec-2025 update; access is gated behind terms and the card lists CC-BY-4.0.

Sources:
- https://aclanthology.org/2026.aacl-srw.38/
- https://huggingface.co/datasets/ai4bharat/IndicVoices
- https://github.com/AI4Bharat/IndicVoices-R
- https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual

### DAMA and PRISM

DAMA (Findings of ACL 2026) reports a U-shaped layer-adaptability pattern, depth-aware rank allocation, SVD initialisation and a frozen middle-layer basis; its paper reports up to 80% fewer trainable parameters and 29% error reduction under extreme data scarcity in its own settings. U-shaped rank allocation and SVD alone are therefore not sufficient novelty claims for PRISM. Compare full fine-tuning, ordinary LoRA, layer-uniform adapters, faithful DAMA-style adaptation and PRISM using the same backbone, data splits, training steps, trainable parameter budget and seeds.

Source: https://aclanthology.org/2026.findings-acl.827/

### Pravega and Hindi-specialist candidates

Pravega is a 297.6M Zipformer2 transducer for 32 languages, including 18 Indic languages. It supports 320ms-chunk streaming and full-context decoding. A 320ms chunk does not guarantee end-to-end response in 320ms on every CPU.

ARTPARK-IISc publishes Hindi-specific Whisper Tiny (37.8M) and Small (241.7M) checkpoints with Apache-2.0 metadata. Benchmark these on independent Hindi speech only after auditing training/evaluation overlap; a model licence does not settle every upstream dataset's rights.

Sources:
- https://huggingface.co/dheeyantra/pravega-streaming-asr-v1
- https://huggingface.co/ARTPARK-IISc/whisper-tiny-vaani-hindi
- https://huggingface.co/ARTPARK-IISc/whisper-small-vaani-hindi

## Immediate execution gates

1. Let the active expanded FLEURS validation run finish; do not duplicate the heavyweight CPU benchmark.
2. Run the new analysis workflow on its completed predictions.jsonl artifact, not a second ASR inference run.
3. Keep FLEURS test sealed until decoder and router policies are locked.
4. Add a separate speaker-disjoint IndicVoices experiment for Assamese, Bengali, Hindi and Odia after terms, exact revision and split provenance are resolved.
5. Add spontaneous, noisy, telephony, code-switch, names and numbers slices before robustness claims.
6. Measure cold-start, peak RAM, warm latency, RTF, WER/CER, empty-output and hallucination rates on target CPUs.

## PRISM evaluation matrix

Compare no adaptation, full fine-tuning, standard LoRA, layer-uniform adapters, DAMA-style rank allocation/SVD and PRISM. Use identical backbone, speaker-disjoint train/dev/test, multiple seeds, fixed steps and matched trainable-parameter budgets. Report low-resource data curves, WER/CER, paired intervals, training time, peak memory, export size and CPU latency. Keep paid compute off by default.
