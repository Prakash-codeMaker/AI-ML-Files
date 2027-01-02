# SOVEREIGN ASR: training strategy against Saaras v4

**Status: research/training plan only. No new SOVEREIGN weights have been trained by this document.** Current deployed code still wraps the third-party IndicConformer 600M checkpoint.

## Executive decision

Do not attempt to pretrain a 3B multilingual speech model from scratch with free CPU jobs. That is not a credible route to beating Saaras v4. Build a reproducible challenge pipeline, establish a strong open checkpoint baseline, then fine-tune on a clearly defined language/domain slice where evaluation can show a real advantage.

The strongest next open checkpoint to evaluate is `bodhan-ai/indic-transcribe-core`:
- the model card lists 25 Indian languages, including Bhojpuri and Bhili;
- it reports 1.2B total parameters and a FastConformer encoder plus Transformer decoder;
- its model card says access requires accepting the repository terms and records the Indic Open Model License plus the NVIDIA Canary base-model terms.

Saaras v4's published support list has 22 Indian languages plus English and does not list Bhojpuri or Bhili. That creates a **coverage opportunity**, not a direct WER victory: do not score an unsupported language as a fabricated model error. Instead, report supported-language coverage separately from WER on overlapping languages.

## What the current evidence says

| System | Current role | What is established |
|---|---|---|
| SOVEREIGN ASR / IndicConformer | Existing local baseline | 600M parameters; 22 advertised languages; real Hindi inference verified; 200-clip four-language benchmark still pending |
| Saaras v4 | Strong current reference | Sarvam describes an audio encoder plus 3B hybrid state-space decoder; latest model in its docs; 22 Indian languages + English; REST clips limited to 30 seconds |
| Indic-Transcribe Core | Stronger next open candidate | 1.2B parameters; 25 languages incl. Bhojpuri and Bhili; terms/access gate; must evaluate locally before adopting |
| Whisper Small/Base | General multilingual references | Already included in the current paired experiment |

Do not use vendor marketing claims as measured project results. Compare predictions on the same frozen samples and the same normalizer.

## Target tracks

### Track A — language coverage advantage
Target Bhili and Bhojpuri first, because these appear in the Indic-Transcribe Core model card but not the published Saaras v4 language list. Confirm the precise dialect/script and assemble a licensed, speaker-disjoint test set. Report coverage as a matrix; do not claim WER superiority where Saaras does not accept or support that language.

### Track B — measurable accuracy advantage
Pick one domain and one or two supported languages (for example agricultural advisory speech, classroom speech, or local customer-support calls). Build a consented, manually transcribed, speaker-disjoint evaluation set containing accents, code-switching, noise and domain terms. Benchmark Saaras v4, Indic-Transcribe Core, IndicConformer and Whisper using the same references. Only a lower WER/CER with a paired confidence interval supports a claim that the fine-tune outperforms Saaras on that slice.

### Track C — offline deployment advantage
Measure the best open candidate on CPU/mobile-class hardware: WER/CER, real-time factor, peak RAM, model size, startup time and energy/thermal cost. Saaras v4 is a hosted API, so local/offline operation is a product capability distinction, not a head-to-head WER claim.

## Training recipe

1. **Freeze the test set first.** Keep test speakers and recordings out of training. Start with 5–10 hours as a pipeline smoke-test, then aim for 100–300+ hours of licensed target-domain speech for a credible adaptation study. Track speakers, locale, channel quality, language, domain and transcript provenance.
2. **Evaluate the strong open checkpoint before training.** Request access to `bodhan-ai/indic-transcribe-core`, read and accept its model and base-model terms, pin its exact revision, then run inference on the same development/test sets. Keep IndicConformer as a small offline baseline.
3. **Choose the supported training path from the actual checkpoint implementation.** Inspect its NeMo/Canary configuration and tokenizer before writing optimizer code. Do not assume a generic Transformers CTC trainer or LoRA will train this encoder-decoder correctly. First prove gradients flow through the intended encoder/decoder, run a tiny overfit test, and verify that loss falls and WER improves on held-out audio.
4. **Fine-tune conservatively.** Begin with decoder-only or parameter-efficient adaptation only if the checkpoint's implementation supports it; otherwise use the upstream supported NeMo recipe. Use mixed precision, gradient accumulation, length bucketing, checkpoint/resume, early stopping on dev WER, and frozen speaker-disjoint test data.
5. **Run ablations.** Compare base vs tuned, decoding settings, VAD/chunking, text normalization, and domain vocabulary. Never leak test transcripts into prompts, keyterms or normalization dictionaries.
6. **Publish the complete model card.** Include exact checkpoint/revision, training-data licences and hours, split construction, compute, hyperparameters, WER/CER by language/domain/accent, confidence intervals, known regressions and model licence notices.

## Free-compute reality

The present execution environment has no CUDA GPU and outbound model download is blocked. The successful GitHub Actions jobs are CPU tests/inference smoke checks, not a training cluster. Do not try to pretrain/fine-tune a 1.2B–3B ASR model on these CPU jobs or silently activate paid cloud GPUs. A free Kaggle/Colab GPU session can be used only when the account actually exposes quota and the selected hardware is shown as free; save checkpoints to durable storage because free sessions can be interrupted. A small smoke test is not a claim of a finished trained model.

## Acceptance criteria for a real win

- Same held-out recordings and references for every compared model.
- At least 300–1,000 utterances in the target slice before making a public superiority claim; expand further for dialect-level conclusions.
- Lower WER and CER than Saaras v4 on the declared supported-language/domain slice, with paired confidence intervals and no normalization advantage.
- Report all failed/unsupported rows; do not silently drop difficult audio.
- Report latency, cost, RAM and offline capability separately from accuracy.
- No broad claim that SOVEREIGN ASR beats Saaras v4 across all 22 languages unless the full, representative multi-language benchmark supports it.

## Official references

- Saaras v4 announcement: https://www.sarvam.ai/blogs/introducing-saaras-v4
- Saaras v4 model/docs and language list: https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras
- Sarvam ASR REST API: https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/rest-api
- Sarvam API price list: https://docs.sarvam.ai/api/getting-started/pricing
- Indic-Transcribe Core model card: https://huggingface.co/bodhan-ai/indic-transcribe-core
- Indic-Transcribe training/data overview: https://ai4bharat.iitm.ac.in/static-blogs/bodhan-asr/bodhan-asr.html
- Existing IndicConformer fine-tuning framework (NeMo-based): https://github.com/AI4Bharat/indicConformer-finetuning

