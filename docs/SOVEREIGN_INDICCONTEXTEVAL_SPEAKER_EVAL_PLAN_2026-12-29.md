# SOVEREIGN — IndicContextEval speaker-grouped evaluation plan

Date: 2026-12-29

## Purpose

Add a larger and statistically more useful natural-speech evaluation after the eQOURSE conversational smoke test. IndicContextEval contains speaker IDs, `code_mixing`, speech style, domain and prompt-level annotations. This lets us analyse Bengali, Hindi and Odia with speaker-clustered uncertainty and separate Read/Extempore and code-mixing slices. It does not contain Assamese, so it must remain a separate three-language benchmark.

## Dataset provenance and pin

- Dataset: `ai4bharat/IndicContextEval`.
- Immutable Hugging Face revision observed on the dataset repository page: `d9c03758652771b6ac9dc98d06a5ba6e15c6bd5a`.
- License declared by the dataset card: CC BY 4.0. Preserve the dataset citation and attribution.
- Repository README source: `AI4Bharat/IndicContextEval` at commit `fe8f683740d6b3d814d8f671d9786ddc37da47c5`.
- The current Hugging Face repository is approximately 6.48 GB and has eight language splits/configurations. Do not clone or download the complete repository as a first step.
- Use only Bengali, Hindi and Odia splits; Assamese is not included.
- The README's example code loads a split using `load_dataset("SakshiJ/IndicContextEval", split="Hindi")`, whereas the current canonical dataset page is `ai4bharat/IndicContextEval`. The implementation must preflight the pinned canonical repository, configs/splits and schema, and stop if the pin no longer resolves. Do not silently fall back to a different copy or revision.

## Available population

| Language | Utterances | Hours | Speakers | Read | Extempore |
|---|---:|---:|---:|---:|---:|
| Bengali | 1,167 | 3.81 | 30 | 770 | 397 |
| Hindi | 3,110 | 9.08 | 124 | 1,237 | 1,873 |
| Odia | 1,836 | 6.07 | 19 | 1,412 | 424 |
| **Target subtotal** | **6,113** | **18.96** | **173** | **3,419** | **2,694** |

Across the full benchmark there are 16,884 utterances, 55.93 hours, 555 speakers, eight Indic languages and 23 professional domains. It has seven contextual prompt levels (L0–L6).

## Fields and reference policy

The dataset viewer exposes `audio`, `reference_text_with_tags`, `reference_text_no_tags`, `reference_text_no_brackets`, `reference_text`, `language`, `duration`, `task_name`, `domain_name`, `domain_description`, `location`, `speech_style`, `code_mixing`, `audio_chunk_description`, `l0_prompt` through `l6_prompt`, `audio_path`, `speaker_id`, `gender`, `age` and `file_name`.

Freeze two distinct transcription targets before model scoring:

1. **Native-script benchmark reference:** `reference_text_no_tags`. The dataset README says its paper WER uses this variant. This is the primary standardized transcription score.
2. **Surface-form/code-mixing sensitivity reference:** `reference_text_no_brackets`, which preserves English named entities inline. This should be a separately named score, not mixed into the official native-only reference score.

`reference_text_with_tags` retains bracketed entity annotations and may be used later for a separately specified named-entity error analysis. Do not accidentally score bracket labels as ordinary speech.

The paper uses Indic NLP Library normalization and clamps WER per sample at 200% of reference length. The first SOVEREIGN implementation should report its own clearly labelled normalized WER/CER. If reproducing the paper's metric, implement and test the exact normalization and per-sample clamping separately; do not label an approximate normalization as paper-equivalent.

## Selection protocol: speaker- and attribute-stratified pilot

- Stream only the target-language splits from the pinned revision; never clone the full 6.48 GB repository as a first step.
- Do not train or tune on this benchmark. There is no published train/dev/test division; all selected rows are evaluation-only.
- Use `speaker_id` in memory only. Select a deterministic speaker-balanced sample with fixed seed and a cap of four utterances per speaker: at most one from each available `code_mixing` × `speech_style` stratum.
- Include all target-language speakers where possible (30 Bengali, 124 Hindi, 19 Odia), but cap utterances per speaker. Record exact per-language speaker and segment coverage. If the available stratum is sparse, report it rather than duplicating rows.
- The current target population contains 173 speakers. Bootstrap resampling must sample whole speakers within each language, not individual clips.
- If streaming cannot expose the expected fields or split names, fail closed and inspect the schema before inference.

## Model comparison

Compare on exactly the same selected segments:

- Pravega beam (known-language routing).
- IndicConformer INT8 CTC (known-language routing).
- IndicConformer INT8 RNNT (known-language routing).
- SraVaani 1.5 Q8_0 GGUF (automatic language detection in the current transcribe.cpp adapter).

Record the routing condition explicitly. Do not imply that auto-detection and language-prompted decoding are identical conditions.

Keep prompt-context experiments separate from this standard ASR baseline. Use L1 (target language specified) only if a prompt-capable system is explicitly evaluated under the same task contract; do not send entity lists or domain context to the ordinary SOVEREIGN decoders. A subsequent L0–L6 context-utilisation study may test models that actually consume those prompts.

## Metrics and uncertainty

1. Per-language WER/CER on `reference_text_no_tags` and separate surface-form WER/CER on `reference_text_no_brackets`.
2. Per-language and macro/micro metrics, split by `code_mixing=true/false` and `speech_style=Read/Extempore`.
3. Domain-wise results where the selected sample has sufficient coverage; avoid ranking domains with only a handful of speakers.
4. Speaker-cluster paired bootstrap (2,000 replicates, fixed seed) for each model versus Pravega within each language. Resample complete speakers with all selected utterances.
5. Mean/p50/p90 latency, RTF, model load time, peak RSS, model size and fixed CPU thread count.
6. Native-script fidelity and Latin/native reference sensitivity. Do not silently transliterate outputs or normalize away English token differences.

## Privacy and artifact policy

- Use `speaker_id` only to construct balanced samples and bootstrap clusters; never write it to artifacts.
- Do not output age, gender, location, demographics, original transcripts or ASR hypotheses.
- Prediction rows contain opaque segment IDs, language, `code_mixing` boolean, speech style, domain, audio hash, error counts and latency. Avoid full file paths if they identify a speaker.
- No raw audio is uploaded as a CI artifact.
- Preserve CC BY 4.0 attribution. No gated access is needed for this repository; do not accept any additional access terms.

## Execution gates

1. Preflight the exact dataset revision, language split names, parquet schema, CC BY 4.0 licence metadata and audio decoding before selecting rows.
2. Assert selected speakers and segment counts per language, including code-mixing and speech-style strata.
3. Run the sampler and metric unit tests before downloading selected audio.
4. Run a small 10-speaker smoke subset per language before the larger stratified sample.
5. Complete matched four-model CPU inference and speaker-cluster bootstrap.
6. Keep IndicContextEval results separate from eQOURSE conversation results and FLEURS read-speech scores.

## Sources

- HF dataset card, stats, schema and prompt levels: https://huggingface.co/datasets/ai4bharat/IndicContextEval
- Pinned dataset repository commit: https://huggingface.co/datasets/ai4bharat/IndicContextEval/commit/d9c03758652771b6ac9dc98d06a5ba6e15c6bd5a
- AI4Bharat benchmark README at commit `fe8f683740d6b3d814d8f671d9786ddc37da47c5`: https://github.com/AI4Bharat/IndicContextEval/blob/fe8f683740d6b3d814d8f671d9786ddc37da47c5/README.md
- Paper: https://arxiv.org/abs/2606.19157
