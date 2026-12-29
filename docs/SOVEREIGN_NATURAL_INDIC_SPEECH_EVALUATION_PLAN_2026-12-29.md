# SOVEREIGN — natural, spontaneous and code-switched speech evaluation plan

Date: 2026-12-29

## Objective

Move beyond FLEURS read-speech development scores. Evaluate SOVEREIGN on spontaneous turns, two-speaker conversational audio, English/Indic code-switching, domain vocabulary, accents and natural turn-taking. Keep this track separate from the FLEURS table: the datasets measure different speech conditions and must never be pooled into one headline WER.

## Dataset 1: eQOURSE Multilingual Indian Conversational Speech

**Status:** public Hugging Face dataset; page declares CC BY 4.0, shows no access-agreement gate, and exposes the audio folder and metadata file.

- Repository: https://huggingface.co/datasets/eQOURSE/multilingual-speech
- Root metadata revision: `68de945ebf85bf150419a895a3ee9653d9372020`.
- Audio-folder revision shown by the repository browser: `ce601c80f7061172080ebebe4713697c563cf2d1`.
- One `metadata.jsonl` file, 168 segment rows, 13 Indian languages.
- All four SOVEREIGN target languages are present: Assamese, Bengali, Hindi and Odia.
- The audio directory is 162 MB. The four target recordings are listed as Assamese 4.66 MB, Bengali 9.36 MB, Hindi 16.9 MB and Odia 14.7 MB (45.62 MB total).
- One full WAV conversation recording per language; metadata rows refer to segment start/end offsets.
- Dataset card describes naturalistic two-speaker conversations, mostly 1–20 second segments, with natural turn-taking, interruptions, expressive prosody and English mixed with local languages.
- Metadata includes speaker labels, conversational roles, region/dialect, recording ID, duration, transcript and domain.

**Use:** initial four-language conversational smoke test, not a leaderboard or statistically conclusive benchmark. The dataset is small and has one source recording per language. It is not speaker-disjoint within each language; segment bootstrap would be misleading. Report only per-language descriptive WER/CER, English/code-switch observations, latency and failure examples. Do not publish speaker profiles or attempt to identify anyone.

**Preflight:** download only the four target WAVs and metadata at the pinned revisions; verify file hashes, row/recording alignment, valid start/end timestamps, non-empty transcript, sample rate, channel count and actual code-switch presence. Keep audio local to the runner and retain only anonymous segment IDs plus hashes in artifacts. Preserve dataset attribution and CC BY 4.0 notices. If the files or license change at the pinned revision, fail closed.

## Dataset 2: AI4Bharat IndicContextEval

**Status:** public Hugging Face dataset page declares CC BY 4.0 and displays audio/text files without an access-agreement gate in the inspected page. Pin an immutable full revision before any download.

- Repository: https://huggingface.co/datasets/ai4bharat/IndicContextEval
- 16,884 utterances, 55.93 hours, 555 speakers, 23 professional domains.
- Eight language configurations: Bengali, Gujarati, Hindi, Malayalam, Marathi, Odia, Telugu and Urdu.
- Overlap with SOVEREIGN's target languages: Bengali, Hindi and Odia. Assamese is not included.
- Includes `speaker_id`, `speech_style` (Read/Extempore), `code_mixing` boolean, duration, domain and reference variants with/without markup.

**Use:** primary speaker-grouped code-mixing/context robustness evaluation for Bengali, Hindi and Odia. Stratify results by language, `code_mixing`, speech style and domain. Use speaker IDs as the bootstrap cluster; never split one speaker across tuning and evaluation. Keep the prompts/context levels out of the standard ASR comparison. They may be studied in a separate context-utilisation track after the plain transcription baseline is locked.

Reference handling must be frozen before scoring. The dataset has tagged, no-tag, and no-bracket reference variants. Keep the original annotations; report a primary surface-form metric that preserves the intended English/native-script spelling, plus a separately labelled normalization sensitivity analysis. Do not silently transliterate all English code-switched words into the local script.

## Candidate coverage and comparison policy

| Candidate | Conversational smoke: as/bn/hi/or | IndicContextEval: bn/hi/or |
|---|---|---|
| Pravega beam | Yes, if source-language routing is supplied | Yes, same language routing |
| IndicConformer INT8 CTC/RNNT | Yes, four declared target heads | Yes, on the three overlapping languages |
| SraVaani 1.5 Q8_0 GGUF | Candidate; verify auto-language behaviour on mixed speech | Candidate; test automatic language handling |
| SraVaani 1.5 sherpa INT8 | Bengali/Hindi only in this conversion | Bengali/Hindi only |

Keep known-language and automatic-language runs distinct. Do not compare an auto-detect model with language-prompted models without clearly labelling the routing condition.

## Metrics

1. Per-language WER and CER, with both native-script fidelity and code-switched surface-form scoring.
2. WER/CER by `code_mixing=true/false`, Read/Extempore/Conversation, domain and duration bucket.
3. Speaker-cluster paired bootstrap confidence intervals on IndicContextEval; 2,000 replicates with fixed seed.
4. eQOURSE per-language descriptive scores only; one conversation per language is insufficient for speaker-cluster confidence intervals.
5. Latency p50/p90, real-time factor, model load time, peak RSS, model size and thread count on the same CPU runner.
6. Code-switch preservation: separately count missed English spans/tokens where annotations support it; do not infer word-level language labels when the dataset has not annotated them.
7. Native-script preservation and normalization sensitivity; preserve digits, punctuation and Latin tokens in the primary verbatim track.

## Training-data policy

Use these two datasets initially for evaluation only. Do not train or fine-tune on the test/benchmark rows. Keep a speaker-disjoint training corpus separate. IndicVoices, Rasa and Svarah are excluded from this workflow until the account holder reviews and accepts their Hugging Face access conditions. The Bengali Common Voice Spontaneous v6 release is too small to anchor a benchmark. CoSHE-500 is CC BY-NC 4.0 and is not in this project's core evaluation path because it imposes non-commercial restrictions; a transcript-only Hinglish release without audio is not an ASR evaluation set.

## Execution sequence

1. Finish and review the current SraVaani Q8_0 FLEURS run; do not cancel it to change the workflow.
2. Add a separate CPU-only natural-speech workflow on a branch based on the reviewed GGUF adapter. Pin the eQOURSE and IndicContextEval revisions and record archive/file hashes.
3. Validate metadata-to-audio alignment and transcript normalization before any inference.
4. Run Pravega beam, IndicConformer CTC/RNNT and SraVaani Q8_0 on exactly the same clips. Report a candidate only where its language coverage is real.
5. Produce separate results for eQOURSE conversational speech and IndicContextEval code-mixed/extempore speech.
6. Promote no model on a tiny smoke test. Require repeated, speaker-grouped evaluation and rights-cleared community conversational data before any broad natural-speech claim.

## Sources reviewed

- eQOURSE card and 168-row schema: https://huggingface.co/datasets/eQOURSE/multilingual-speech
- eQOURSE README and language/audio schema: https://huggingface.co/datasets/eQOURSE/multilingual-speech/blob/68de945ebf85bf150419a895a3ee9653d9372020/README.md
- eQOURSE WAV inventory: https://huggingface.co/datasets/eQOURSE/multilingual-speech/tree/ce601c80f7061172080ebebe4713697c563cf2d1/audio
- IndicContextEval card, schemas and speaker/code-mixing fields: https://huggingface.co/datasets/ai4bharat/IndicContextEval
- Indic ASR dataset inventory: https://huggingface.co/collections/ranjithraj/indic-asr-datasets
- CoSHE-500 licence and scope (excluded): https://huggingface.co/datasets/Trelis/CoSHE-500
- AI4Bharat Rasa access conditions (excluded pending operator review): https://huggingface.co/datasets/ai4bharat/Rasa
- AI4Bharat Svarah access conditions (excluded pending operator review): https://huggingface.co/datasets/ai4bharat/Svarah
- SpeechArenaBench scope and access conditions (TTS-focused, excluded): https://huggingface.co/datasets/ai4bharat/SpeechArenaBench
