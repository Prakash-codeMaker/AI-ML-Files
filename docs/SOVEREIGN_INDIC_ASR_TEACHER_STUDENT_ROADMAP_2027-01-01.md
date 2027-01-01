# SOVEREIGN: Indic ASR teacher–student research roadmap

**Research snapshot:** 1 January 2027  
**Target languages:** Assamese (as), Bengali (bn), Odia (or)  
**Release baseline:** upstream SOVEREIGN TinyASR INT4, fixed beam 4  
**Benchmark discipline:** pinned FLEURS validation manifest; publisher TEST excluded

## Executive decision

Do not download an English-only 34M model and expect it to become an Indic ASR teacher. The closest known 34M reference is Moonshine Streaming Tiny. It is MIT-licensed and useful as an edge-architecture reference, but the published 34M checkpoints cover English, Arabic, German, Japanese, Mandarin, Spanish, Tagalog and Vietnamese—not Assamese, Bengali or Odia. Its 123M/245M variants do not solve the target-language gap either. The advertised 30M AI4Bharat IndicConformer is a more relevant design reference, but its public repository still has an open request for the 30M weights; the currently downloadable IndicConformer multilingual checkpoint is 600M. See the [Moonshine model matrix](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md), [Moonshine Streaming card](https://huggingface.co/moonshine-ai/moonshine-streaming-small), [AI4Bharat model page](https://ai4bharat.iitm.ac.in/areas/model/ASR/IndicConformer/), and [open 30M-weight release issue](https://github.com/AI4Bharat/IndicConformerASR/issues/33).

The practical route is therefore: (1) benchmark the best lawful Indic-capable teachers on exactly the same speaker-disjoint audio; (2) use licensed labelled data plus high-confidence, multi-teacher pseudo-labels; (3) train a compact script-aware student; (4) quantize and evaluate it on real target hardware. Model distillation must use authorized public model outputs and datasets. This plan does not attempt to recover private model weights, hidden training corpora, gated data without permission, or confidential service internals.

## 1. Candidate model matrix

| Candidate | Size / package | Target coverage | License/access | Decision |
|---|---|---|---|---|
| [Moonshine Streaming Tiny](https://huggingface.co/moonshine-ai/moonshine-streaming-small) | 34M params | No Assamese/Bengali/Odia release | MIT; public | Architecture/latency reference only. Not an Indic teacher or a checkpoint to fine-tune blindly. |
| [Moonshine multilingual family](https://github.com/moonshine-ai/moonshine/blob/main/docs/models/available-models.md) | 34M in several languages | Arabic, German, Japanese, Mandarin, Spanish, Tagalog, Vietnamese, English; no target language | MIT streaming checkpoints | Confirms small streaming transformers are feasible, not that English weights transfer to eastern Indic scripts. |
| [SraVaani 1.5](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5) / current Vaani family | ~458M for 1.5; Vaani's current public model overview lists SraVaani 1.0 at 430M | Assamese, Bengali, Odia among 65 language/dialect coverage | MIT; Hugging Face gated acceptance | **Primary teacher candidate** if model terms and access are accepted. Strong Indian-speech fit, but 1.5 must be benchmarked on our exact manifest. |
| [IndicConformer multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) | 600M | Assamese, Bengali, Odia among 22 languages | MIT; repository/data acceptance may be required | **Second clean teacher candidate** for consensus and benchmark. Do not claim the advertised 30M is downloadable until the weights are released. |
| [IndicConformer-120M per-language CTC ONNX](https://huggingface.co/sulabhkatiyar/indicconformer-120m-onnx) | ~120M per language; one ~470 MB ONNX file plus vocabulary for each selected language | Separate Assamese, Bengali and Odia models | Hub metadata currently says MIT; older project note says CC BY 4.0, so exact pinned-weight rights remain unresolved at revision `16f1697d0631c9bb88e371fca24577efe0aa8617` | **Inference-only CPU comparator** in the shared 90-clip harness. Not the official 600M checkpoint; do not use outputs for distributable student training until provenance/license conflict is reconciled. |
| [Indic-Transcribe Core](https://huggingface.co/bodhan-ai/indic-transcribe-core) | 1.2B; 4.6GB checkpoint | Assamese, Bengali, Odia among 25 languages; code-mixing and language ID | Custom Indic Open Model License v1.0; gated acceptance | Strong **optional upper-bound teacher**. Distillation is expressly permitted for internal use, but externally shared derivatives carry the same license; third-party hosted inference has written-approval/open-release conditions. Check the upstream Canary component terms too. |
| [Hima-ASR ONNX](https://huggingface.co/Prahaladha/hima-asr-ONNX) | ~0.46B; q4 encoder + int8 decoder package | Assamese, Bengali, Odia | Apache components plus Gemma Terms for decoder | Keep as an evaluation comparator. Do not use its outputs in a distributable student until Gemma derivative-training terms have been separately reviewed. |
| [Whisper Tiny](https://github.com/openai/whisper) | 39M | Multilingual, but weak on these low-resource languages in the published original FLEURS table | MIT | Not a first-choice target-language teacher. Use only as a low-cost baseline. |

### What the numbers do and do not say

Indic-Transcribe Core reports Voice of India **OIWER** of 8.2 Assamese, 4.3 Bengali and 8.7 Odia. OIWER uses multiple references and accepts selected orthographic variants. These are useful published results, but they are **not comparable numerically** with our ordinary single-reference FLEURS WER/CER. Its 1.2B parameters, 4.6GB fp32 checkpoint and supported language set are specified in its model card. See [model card and benchmark table](https://huggingface.co/bodhan-ai/indic-transcribe-core).

SraVaani 1.0's current Project Vaani page reports 430M parameters, MIT, 65 languages, and per-benchmark WER; its FLEURS WER entries are 18.8 Assamese, 15.2 Bengali and 20.3 Odia. SraVaani 1.5 has already been benchmarked in this repository on the pinned common audio manifest only as a gated provider slot, not as a completed teacher run. We must not mix SraVaani 1.0 and 1.5 model-card values. See [Project Vaani SraVaani page](https://vaani.iisc.ac.in/models/sravaani).

## 2. Our cross-verified starting point

### Same-audio SOVEREIGN vs Hima

The pinned public Hima model revision is `18fa854f8ecaf2f48fe7416035643f86da3834d8`. It was compared on the same 90 FLEURS validation clips (30 per language) as SOVEREIGN, with the same normalization and no prompts, vocabulary hints or transcript correction.

| System | Macro WER | Macro CER | Mean inference latency |
|---|---:|---:|---:|
| SOVEREIGN upstream INT4, beam 4 | 18.83% | 4.64% | 0.255 s/clip in the pinned benchmark run |
| Hima q4 ONNX / int8 decoder | 18.05% | 4.51% | 0.967 s/clip in the pinned benchmark run |

Hima minus SOVEREIGN WER is -0.800 percentage points, paired language-stratified utterance-bootstrap 95% CI [-2.548, +0.958] pp. CER delta is -0.126 pp, 95% CI [-0.958, +0.658] pp. Both intervals cross zero. Hima is about 3.8x slower on that runner. This is an interesting benchmark, not a statistically established superiority claim. See [pinned benchmark run #53032689015](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53032689015).

### New aggregate error-profile diagnostic

The new [error-profile workflow #53090497711](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53090497711) succeeded and uploaded [aggregate artifact 18382830161](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53090497711/artifacts/18382830161). It aligns words and Unicode codepoints in memory and retains only aggregated counts and codepoint pairs—no references, hypotheses, words or per-utterance rows.

| Language | SOV WER | Hima WER | Hima had fewer word errors on | SOV had fewer word errors on | Ties |
|---|---:|---:|---:|---:|---:|
| Assamese | 18.75% | 19.93% | 8/30 | 10/30 | 12/30 |
| Bengali | 15.66% | 15.47% | 10/30 | 10/30 | 10/30 |
| Odia | 22.07% | 18.74% | 13/30 | 2/30 | 15/30 |

**Odia is the clearest teacher signal:** Hima had fewer word errors on 13 clips; SOVEREIGN on 2; 15 tied. It also had fewer character errors on 16 clips versus 6 for SOVEREIGN (8 ties). This is descriptive on only 30 clips, not a significance test. Both systems share recurring Odia confusions, including `U+0B35 ORIYA LETTER VA → U+0B71 ORIYA LETTER WA` (six occurrences each), while Hima reduces the Odia word-edit operations from 91 substitutions / 21 deletions / 14 insertions to 77 / 20 / 10. That is a high-value target for native-speaker adjudication and targeted Odia speech coverage.

Assamese and Bengali do not share that same profile:
- Assamese SOV has many word substitutions (89), as does Hima (99); repeated vowel-sign confusions include Bengali-script `U+09C0` and `U+09BF`.
- Bengali SOV has more word substitutions (63) but also 66 codepoint deletions; Hima reduces codepoint deletions to 19 but has 60 codepoint insertions. This suggests the next data audit should examine short function words, vowel marks and segmentation—not just beam width.
- Odia is substitution-heavy for both; its top shared codepoint confusion and error counts justify a specific Odia challenge set.

The per-language beam sweep also failed to generalize: selected beams 6/6/2 produced 19.010% WER and 4.929% CER versus beam-4's 18.826%/4.640%, with 4.8% higher mean latency. Keep beam 4. See [workflow #53089387349](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53089387349).

## 3. Training data: stream, filter and preserve provenance

### Highest-value sources

1. **[Project Vaani](https://huggingface.co/datasets/ARTPARK-IISc/Vaani)** — CC-BY-4.0; currently about 31,278 hours of spontaneous image-prompted speech from about 156K speakers across 165 districts and 105 languages. The card says 2,122 hours are transcribed across the whole corpus, not per target language. The schema exposes `isTranscriptionAvailable`, `transcript`, `speakerID`, and also sensitive location/demographic fields. Stream only Assamese/Bengali/Odia configs; separate the labelled subset from the unlabelled pool; do not store pincode, state, district, gender or speaker image fields in the training manifest. Use HMAC speaker-group IDs for split enforcement. The data is gated and requires an explicit access request/accepted terms. See [current Vaani dataset card](https://huggingface.co/datasets/ARTPARK-IISc/Vaani).

2. **[Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath)** — 1,684 hours of human-labelled speech across 12 languages including Bengali and Odia, but not Assamese. It is gated. Its card describes CC0 packaging but also says source text came from IndicCorp and the dataset publisher does not own that raw text; preserve source provenance and review the applicable text rights. Do not represent the full 1,684 hours as Bengali/Odia-only. See [dataset card](https://huggingface.co/datasets/ai4bharat/Kathbath).

3. **[Shrutilipi](https://huggingface.co/datasets/ai4bharat/Shrutilipi)** — more than 6,400 hours across 12 languages including Bengali and Odia, but not Assamese; mined audio-text pairs from All India Radio news bulletins, CC-BY-4.0, gated acceptance. It is domain-skewed and automatically mined at document scale, so require alignment/quality filtering before student training. See [dataset card](https://huggingface.co/datasets/ai4bharat/Shrutilipi).

4. **FLEURS** — use the repository's allowlisted TRAIN material only for training and its separate validation manifest for threshold calibration/evaluation. The publisher TEST split remains locked. The exclusion ledger and exact manifest hashes remain required.

### Extraction policy

- Use HF `streaming=True` for the large Vaani/Kathbath/Shrutilipi datasets. Never pull full 80–300GB language configs just to discover that most rows are unlabelled or filtered out.
- Split Vaani/Kathbath by speaker before teacher inference; prevent the same speaker/source audio from appearing in train, calibration and test.
- Use Vaani's `isTranscriptionAvailable` to route labelled rows to supervised training and unlabelled rows to pseudo-labelling. The 2,122-hour figure is global, not the target-language allocation.
- Deduplicate exact audio hashes and near-duplicate segments; keep source dataset, row id, license, audio hash and speaker-group HMAC. Drop image and geographic metadata.
- For Shrutilipi, reject weak alignments, overlapping/partial transcript matches, clipped boundaries, repeated segments and low-quality audio. Keep news-domain examples separately balanced against spontaneous speech.
- Keep all publisher test audio/labels outside training, tuning and threshold calibration.

## 4. Distillation design: don't mix incompatible logits

The teacher tokenizers and output spaces differ: SOVEREIGN/TinyASR uses a 3,584-token Indic tokenizer; Indic-Transcribe Core uses a 7,152-token BPE vocabulary; SraVaani/IndicConformer use their own vocabularies. Direct KL over raw vocabulary logits is invalid unless a token mapping and aligned decoder semantics are deliberately implemented. The fast, defensible first stage is **sequence-level distillation**: teachers produce native-script transcripts; the student learns those text targets under its own tokenizer. Hidden-state distillation can be researched separately if teacher encoders are accessible and an adapter/projection objective is specified.

Recommended sequence:
1. Gold supervised stage: combine licensed transcribed Vaani, Kathbath Bengali/Odia, Shrutilipi Bengali/Odia and the existing FLEURS TRAIN slices. Keep Assamese balance through Vaani/FLEURS and any separately cleared Assamese corpus.
2. Teacher inference: primary clean-license pair = SraVaani 1.5 + IndicConformer 600M. Add Indic-Transcribe Core as a high-capacity optional third teacher only when the project accepts the Indic Open Model License obligations. Keep Hima out of distributable student pseudo-labeling until Gemma Terms have been resolved.
   - The 120M ONNX IndicConformer export is an additional inference-only comparator. Hugging Face repository metadata currently declares MIT, while an earlier project note says CC BY 4.0; until the precise pinned checkpoint's provenance and rights are reconciled, keep its outputs out of any distributable student's pseudo-label corpus.
3. Agreement filtering: run at least two independent, allowlisted teachers on identical audio; select the medoid transcript only when language/script checks pass and agreement thresholds calibrated against a speaker-disjoint gold dev set meet a target precision. Disagreements go to native-speaker review or are discarded. Do not trust model-reported confidence without per-teacher calibration.
4. Student sequence distillation: train with gold labels at higher weight, accepted pseudo-labels at lower weight; balance language, domain and accent. Use explicit language IDs, script-aware normalization and duration-balanced batching.
5. Compact student: compare a 30–40M per-language model against a 60–100M shared encoder with language-conditioned/script-specific heads. A single 34M shared model may be capacity-limited for three language varieties; the correct size must be chosen from a measured accuracy/latency/size Pareto frontier, not guessed from Moonshine's English results.
6. Compression: train in FP32/BF16 as hardware allows, then compare INT8 and mixed INT4 exports. Check the exact exported native runtime, not only Python decoder outputs.

The pseudo-label builder is now in [`experiments/build_indic_consensus_pseudolabels.py`](../experiments/build_indic_consensus_pseudolabels.py). It enforces 2+ distinct allowlisted teachers, same-audio hash matching, language/script checks, transcript-agreement thresholds, train-only rows, and HMAC speaker grouping; individual teacher hypotheses and raw speaker IDs are not written to its output. Its synthetic unit workflow [#53091310358](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53091310358) passed. Thresholds are deliberately marked as calibration inputs, not proven universal cut-offs.

### License gate for Indic-Transcribe Core

The model card grants access under the **Indic Open Model License v1.0**, not MIT/Apache. The license expressly includes models trained substantially on its output within the definition of a derivative. Internal-use fine-tuning/distillation is permitted; if a derivative is distributed or hosted for third parties, it must carry the same license and attribution. Third-party hosting generally needs prior written approval unless the open-release waiver or an eligible public-interest exception applies. It also asks users to verify upstream component terms; its listed base is NVIDIA Canary 1B v2. See [full license](https://github.com/Bodhan-AI/bodhan-model-info/blob/main/licenses/indic-open-model-license/v1/Indic_Open_Model_License.md) and [license deed](https://github.com/Bodhan-AI/bodhan-model-info/blob/main/licenses/indic-open-model-license/v1/Indic_Open_Model_License_Deed.md). This makes it a useful **optional** teacher, not the default source for an Apache/MIT-only student.

## 5. Benchmark and promotion gates

- Expand beyond the 90-clip FLEURS comparison before any student/model selection: target at least 1,000 speaker-disjoint utterances per language, spanning read speech and spontaneous speech, plus separate domain slices.
- Keep FLEURS WER/CER and Voice of India OIWER as separate metrics; never rank models by mixing OIWER and single-reference WER.
- Score WER, CER, per-speaker/per-domain error, utterance-level paired bootstrap CIs, RTF, p50/p95 latency, peak RAM, model disk size and energy where target hardware allows.
- Use the fixed beam-4 upstream INT4 model as the baseline. Evaluate each quantized artifact using the same native CPU/mobile runtime that will ship.
- No checkpoint promotion unless the model shows a statistically robust improvement on the larger speaker-disjoint evaluation, does not materially regress any target language, and meets the actual device latency/memory budget.
- Preserve exact source/model revisions, hashes, dataset license provenance, teacher set, filter thresholds and run IDs in every artifact.

## 6. What is actually ready vs what is blocked

**Ready now**
- SOVEREIGN baseline and pinned Hima comparison completed.
- Beam experiment completed and rejected for promotion.
- Aggregate error-profile workflow completed.
- Consensus pseudo-label builder committed and synthetic self-tests passed.
- The pinned IndicConformer-120M CTC ONNX runtime is integrated and its six synthetic runtime tests pass in [CI run #53093316525](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53093316525); a new opt-in run flag adds it to the same 90-clip SOVEREIGN benchmark. Real WER/CER metrics are pending. Its checkpoint license metadata conflict is explicitly gated to inference-only use.
- Vaani extraction now supports a schema-only preflight (`--schema-only`) and reports structural fields only; it also deduplicates audio hashes across all three target-language configs.

**Needs accepted access / secret configuration**
- SraVaani 1.5 gated model weights and Vaani gated dataset.
- Official IndicConformer 600M/monolingual NeMo checkpoint access and the appropriate NeMo environment. The separate 120M community ONNX export is public at its pinned revision and uses CC-BY-4.0 attribution terms.
- Kathbath and Shrutilipi gated dataset access.
- Indic-Transcribe Core gated model access plus acceptance of its custom license.
- Store the approved Hugging Face read token as GitHub Actions secret `HF_TOKEN`; never paste tokens into chat or commit them.

**No claim of completed large-scale distillation is made.** No new teacher corpus was downloaded, no new pseudo-label corpus has been generated, and no new student checkpoint has been trained in this run. The next decisive experiment is an authorized parallel teacher pass on a speaker-disjoint Vaani train subset, followed by consensus filtering and a baseline student run. The current release model remains unchanged.


## 7. Bounded Vaani data extractor added

A streaming extractor is now available at [`experiments/stream_vaani_asr_data.py`](../experiments/stream_vaani_asr_data.py). It requests only the three target-language TRAIN configurations, keeps separate labelled and unlabelled pools, converts audio to mono 16 kHz WAV, deduplicates by audio hash, and preserves only source/license/row provenance, duration, language and an HMAC speaker-group key. It explicitly drops Vaani geography, demographics, images and raw speaker IDs. It uses bounded per-language labelled/unlabelled quotas rather than downloading every language config.

Example after accepted Vaani dataset access and setting a private project salt:
```bash
export HF_TOKEN=<your-approved-read-token>
export SOVEREIGN_SPEAKER_HASH_SALT=<random-secret-of-at-least-24-characters>
python experiments/stream_vaani_asr_data.py \
  --output-root ./private_data/vaani-indic \
  --max-labelled-per-language 1000 \
  --max-unlabelled-per-language 10000
```
Keep the output directory private; it contains licensed audio and (for the labelled pool) transcripts. Do not upload raw manifests/audio to public GitHub artifacts. The extractor's script/metadata privacy checks and the pseudo-label builder's synthetic agreement checks both passed in [fast CI workflow #53091524988](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53091524988).

The extractor was not run against the gated dataset in this task: access must first be accepted under the dataset card and a valid HF credential placed in the private environment. The requested quotas are caps; if a Vaani config has fewer labelled examples than requested, the report records the partial count rather than pretending it reached the target.

Before bulk extraction, run `python experiments/stream_vaani_asr_data.py --schema-only` with accepted Vaani access. It reads one streamed TRAIN row from each target config, checks the required fields (`audio`, `isTranscriptionAvailable`, `transcript`, `speakerID`, `UtteranceSequenceID`) and decoded audio mapping, and prints field names/shape only. It does not save audio, transcripts or speaker identifiers. This is a runtime schema check, not a substitute for accepted gated access.
