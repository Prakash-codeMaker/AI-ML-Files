# SOVEREIGN PRISM reverse-engineering and readiness audit

**Audit date:** 29 December 2026  
**Scope:** historical PRISM 0.1–0.2.8 claims, recovered source/harness archives, public research reconstruction, model/data compatibility and the shortest honest route to a real result.

## Executive assessment

SOVEREIGN has a substantial research and benchmark software foundation. It does **not** yet have a verified, trained PRISM checkpoint or a measured PRISM improvement.

The important correction is to separate four things that earlier release notes sometimes placed together:

1. Historical implementation claims in release hand-off notes.
2. Verified source artifacts that can actually be inspected and run.
3. Reconstructed method definitions derived from public research papers.
4. Real ASR evidence from a frozen model and real held-out recordings.

At this audit, the 0.2.2–0.2.6 source ZIPs described in historical hand-off text are not present in the recovered Library or current repository. The 0.2.7/0.2.8 artifacts are reproducibility harnesses and protocol files, not the original custom PRISM training kernel. Therefore, no current code should be described as a verified restoration of the 0.2.6 kernel.

**What is close:** a well-specified and testable first experiment, with privacy/licensing controls and a public-data fallback.

**What is not close yet:** a trained SOVEREIGN Core model, proof that PRISM beats LoRA/base, spontaneous-speech generalization, or an Edge model that outperforms leading commercial systems.

## 1. Historical PRISM lineage — evidence level

The historical project hand-off file in the Library reports the following sequence. These entries are preserved as project-history claims; the source archives themselves were not available to verify every implementation detail.

| Version | Historically reported work | What the hand-off explicitly says remained undone |
|---|---|---|
| 0.1 | SVD-summed adapter research kernel; language-specific updates; teacher consensus; grapheme residual analysis; CTC blank/nonblank KD; dynamic routing; provenance safeguards; 110 tests | No real speech inference or training |
| 0.2.1 | OmniASR CTC integration and training pipeline; checkpoint safeguards; 154 tests | No pretrained model load, real fine-tuning or trained checkpoint |
| 0.2.2 | Reconstruction metadata, language-routed batched CTC inference, CLI; 159 tests | Synthetic/toy inference tests only; no real speech result |
| 0.2.3 | Speaker holdout, paired evaluation, manifest/checkpoint fingerprints; 168 tests | No real speech WER/CER or training |
| 0.2.4 | FLEURS staging and stricter read-speech claims; 175 tests | No actual dataset staged or real inference |
| 0.2.5 | IndicVoices-R stager and cross-language speaker grouping; 183 tests | Real archive not downloaded; licence discrepancy unresolved |
| 0.2.6 | Corrected IndicVoices-R archive URL and explicit training hold; 187 tests | DNS failure before data download; no model inference/training |
| 0.2.7 | Frozen-base and execution supplements | README says the original 0.2.6 source was needed for adapter integration |
| 0.2.8 | Baseline, data-intake, evaluation and research harnesses | README explicitly says it does not contain the original custom PRISM kernel |

### Recovery search

The Library scan covered 3,868 items across 20 pages. Exact PRISM archive-name search found 0.2.7 baseline/execution harnesses and 0.2.8 execution/research harnesses, but not the historical 0.2.2, 0.2.3 or 0.2.6 full source ZIPs/wheels. The current repository has no earlier PRISM kernel branch or source directory matching that missing release.

The recovered 0.2.8 research harness supplies a useful experiment matrix and ablation list. It does not supply the SVD-summed adapter implementation, tensor wiring, model target-module paths, initialization code or optimizer integration.

**Decision:** do not relabel an ordinary LoRA or an independently re-created adapter as “the original PRISM 0.2.6 implementation.” The next implementation should be versioned as a transparent reconstruction (for example, PRISM-R1) until the original archive/commit is recovered.

## 2. Reverse-engineered method: what can be reconstructed precisely

### 2.1 SumRA basis — paper-defined, mathematically recoverable

The ICLR 2026 SumRA paper defines a low-rank update:

    W' = W0 + BA
    A ∈ R^(r×k), B ∈ R^(d×r)

For a target frozen weight matrix W0, compute:

    W0 = U Σ Vᵀ

Each row ai of A is a sum of weighted right-singular vectors:

    ai = Σ(j in Si) sqrt(σj) vj

The sets Si must be disjoint and partition the singular-vector indices, so the rows of A are orthogonal. The paper compares block, interleave and greedy assignment. Block assignment clusters high-value singular directions and can cause destructive interference; interleave and greedy distribute singular-value load more evenly. Its table initializes B=0, freezes A, fine-tunes B, and shares the frozen A basis across tasks while keeping task-specific B updates.

The paper reports a multilingual Whisper experiment on five new Common Voice languages with 10 hours per language, where SumRA reduced WER from 14.42% to 12.41% compared with its LoRA baseline while using 50% fewer trainable parameters. These are the authors' results, **not** a SOVEREIGN result.

Primary source: https://proceedings.iclr.cc/paper_files/paper/2026/hash/93b11b5128ced940120f41ce9b216f39-Abstract-Conference.html  
Full paper: https://proceedings.iclr.cc/paper_files/paper/2026/file/93b11b5128ced940120f41ce9b216f39-Paper-Conference.pdf

**Implementation implications for SOVEREIGN:** compute SVD on each exact selected backbone weight tensor; implement both interleave and greedy assignments; store basis fingerprints, matrix shapes, singular-value ordering and target module names; initialize B=0; prove that the adapter produces a numerically zero delta at initialization; and test that only intended B tensors receive gradients. Do not substitute randomized or principal-only SVD and claim paper-aligned SumRA.

### 2.2 DAMA depth prior — separate, paper-defined design principle

DAMA reports a U-shaped adaptability pattern: early and late layers need more language-specific capacity, while intermediate layers retain more shared semantics. It uses depth-aware capacity, SVD-based initialization and a frozen middle-layer basis. Its reported results are on the authors' own models, languages and datasets; they do not transfer automatically to OmniASR.

Primary source: https://aclanthology.org/2026.findings-acl.827/

**Implementation implication:** measure the actual target backbone's layer count and module types first. Define and freeze an explicit per-layer rank schedule, then compare it with uniform-rank SumRA. The U-shaped prior should be an independently toggled ablation. Do not assume Whisper layer indices or dimensions apply to OmniASR.

### 2.3 Residual-informed training — project hypothesis requiring a controlled ablation

The historical PRISM notes describe mining grapheme-level substitutions, deletions and insertions and using those residuals to rank training examples or augmentation choices.

Safe, testable version:
- Compute residuals on the **development** set only.
- Group errors by language, grapheme, acoustic condition and scenario.
- Convert DEV statistics into a predeclared training-sampler policy.
- Apply the policy only to training examples.
- Keep a uniform sampler arm with the same update budget.
- Never mine or tune on the final test set.

A residual sampler must not silently duplicate a few difficult speakers or overfit to a tiny set of phrases. Cap per-speaker and per-phrase influence, report effective sample counts, and keep the selection policy fixed before opening TEST.

### 2.4 Independent-teacher consensus — safe pseudo-label governance

The historical design proposes language/domain-specific reliability calibration, weighted consensus/medoid selection and abstention. Reconstruct it as follows:
- Separate genuinely different teacher families; multiple checkpoints from the same family are not independent votes.
- Calibrate each teacher on human-labelled DEV for the language/domain.
- Use sequence-level agreement or a weighted medoid so different tokenizers can still be compared.
- Abstain when teachers disagree or confidence is uncalibrated.
- Cap pseudo-label weight and retain teacher revision, raw output, normalization policy and acceptance reason.
- Use pseudo-labels on TRAIN only; do not send held-out TEST audio to teachers.

Consensus is a quality-control filter, not proof that a transcript is correct. Human audits of accepted and rejected samples remain required.

### 2.5 CTC blank/nonblank distillation — use a progressive objective, not naive KL

Research on CTC distillation notes that output posteriors are highly peaked and dominated by blank frames. A progressive alternative first teaches blank/nonblank frame discrimination, then balances blank and nonblank representations, and only then applies factorized posterior distillation alongside supervised CTC.

Sources:
- https://www.sciencedirect.com/science/article/pii/S0167639324000438
- https://arxiv.org/abs/2401.02046

**Compatibility rule:** posterior KL is valid only when teacher/student output vocabularies and token IDs align. Independent teachers with different tokenizers should contribute sequence-level pseudo-labels or a documented representation projection, not a naively averaged logit tensor.

### 2.6 Dynamic layer skipping — compatibility is not established for OmniASR

CTC blank-triggered layer skipping has been studied by attaching an intermediate CTC head and using its blank probabilities to decide whether later encoder layers can be skipped. The paper reports a speed/accuracy trade-off on its own conformer architecture.

OmniASR's public Transformers documentation describes final CTC transcription and no language hint. It does not establish that the available checkpoint exposes intermediate CTC heads or that its layers can be skipped safely. Dynamic skipping is therefore **not** a drop-in feature for our current candidate.

Source: https://arxiv.org/abs/2401.02046  
OmniASR model documentation: https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/omniasr_ctc.md

**Decision:** benchmark ordinary batching, duration bucketing, INT8 and risk-based fallback first. Add frame-level blank-trigger skipping only if the exact architecture supports intermediate heads and the method is retrained/validated end-to-end. Do not advertise it as implemented on OmniASR today.

## 3. Backbone decision and compatibility gates

Candidate first CTC backbone: hf-audio/omniasr-ctc-300m-v2 (public model metadata: approximately 326M parameters, AutoModelForCTC, Apache-2.0 metadata; language tags include Assamese asm, Bengali ben, Hindi hin and Odia ory).

The model is a **candidate**, not a validated optimum. Current Transformers documentation says this CTC path emits lowercase text without punctuation and does not accept a language hint. That affects text normalization, language routing and evaluation policy.

Before any PRISM adapter is inserted:
1. Pin model and tokenizer to immutable commits.
2. Load weights on a network-enabled, free runtime.
3. Enumerate exact projection/module names, shapes, tied weights and layer indices.
4. Run greedy base inference on real audio and save raw predictions.
5. Verify deterministic reload and identical predictions before/after a zero-initialized adapter insertion.
6. Only then compare trainable modules and memory budgets.

The 326M model is too large to assume fast CPU training. A small CPU inference smoke test may be practical on a sufficiently provisioned free runner, but full fine-tuning should not be planned for a low-memory laptop CPU.

## 4. Dataset routes, ranked by the claim they can support

| Route | What it gives us | Current barrier / limitation | Recommended role |
|---|---|---|---|
| AI4Bharat IndicVoices | Natural, extempore and conversational speech; speaker metadata on public card | Hugging Face repository remains gated; user must accept its terms; actual speaker-ID global scope still needs validation | Primary spontaneous-speech research target |
| Mozilla Common Voice 28.0 | CC0-1.0 read speech, hashed opaque client_id, transcript and audio; four relevant language releases | Download is via Mozilla Data Collective; account credentials and acceptance of exact release terms are required; no speaker identification, voice cloning or re-hosting | First controlled read-speech adaptation pilot |
| Google FLEURS | Public CC-BY-4.0 read-speech benchmark; useful frozen-base comparison | Converted schema lacks row-level speaker IDs; not spontaneous speech | Secondary evaluation / fast baseline |
| IndicVoices-R | Enhanced/restored natural-speech derivative with broad language coverage | AI4Bharat GitHub/HF materials say CC-BY-4.0 while AIKosh says CC-BY-ND-4.0 | Hold training/derivatives until publisher resolves licence conflict |
| Kathbath | Large labelled Indian speech candidate | Gated and earlier source audit found conflicting licence descriptions | Hold pending gate and licence review |

### Common Voice 28.0 — actual published data sizes

The four official language release pages report:
- Assamese (as): 1,766 validated clips, 2.87 validated hours; 161.98 MB archive.
- Bengali (bn): 40,607 validated clips, 49.31 validated hours; 24.86 GB archive.
- Hindi (hi): 10,923 validated clips, 15.33 validated hours; 548.66 MB archive.
- Odia (or): 1,838 validated clips, 2.82 validated hours; 794.50 MB archive.

Together this is **55,134 validated clips and 70.33 validated read-speech hours**, based on the publisher's release datasheets, not on data staged by SOVEREIGN. The Bengali archive is unusually large relative to its validated subset, so the lowest-friction first pilot is Hindi; Assamese and Odia should be evaluated with per-language uncertainty because their validated pools are small. Bengali should be staged separately after the smaller pipeline is proven.

Official release pages:
- Assamese: https://mozilladatacollective.com/datasets/cmxnuhwcn006w07o0jhw371t0
- Bengali: https://mozilladatacollective.com/datasets/cmxnx10l300fv07o00x3agpve
- Hindi: https://mozilladatacollective.com/datasets/cmxnvf0jj00a107o0f9rcrwis
- Odia: https://mozilladatacollective.com/datasets/cmxnvg4oh00a707o0x782atby

The pages state CC0-1.0, but also forbid speaker identification, voice cloning/imitation and re-hosting/re-sharing. The Mozilla Data Collective API documentation says users create API credentials, authenticate, and accept the exact dataset terms before downloads. A CC0 label is not permission to ignore those dataset-specific restrictions.

The new local stager (sovereign_speech_lab/stage_common_voice_v28.py) is only a preparation tool. It does not download data, accept terms, or upload audio. It requires a private HMAC secret and explicit operator attestation, converts local MP3 to 16 kHz mono PCM-16, groups the opaque client_id only for split hygiene across language releases, and writes local HMAC-pseudonymized manifests. It is not yet run on real Common Voice recordings.

## 5. Readiness scorecard — do not add these into a single percentage

| Milestone | Current state | Evidence | Remaining work |
|---|---|---|---|
| Research concept | Substantially specified | Historical design notes + SumRA/DAMA/CTC papers | Freeze the reconstructed PRISM-R1 specification and ablations |
| Original PRISM 0.2.6 source fidelity | **Blocked** | Full Library scan; 0.2.7/0.2.8 harnesses only | Recover original ZIP/commit or formally adopt a separately versioned reconstruction |
| Data intake software | Strong synthetic coverage | HMAC split/audit and Common Voice stager tests | Run against a user-authorized real local release |
| IndicVoices data access | **Blocked by gate** | Hub still reports gated | Account holder accepts terms; authenticated schema and speaker scope verification |
| Alternative read-speech data | **Acquisition-ready, not staged** | Common Voice 28 official metadata and local stager | User accepts MDC terms, downloads first Hindi release, runs local stager |
| CTC backbone | Candidate selected | Public model metadata/docs | Pin revision, load weights and run real base inference |
| Base WER/CER on the new data | **Not run** | No staged audio/model inference in this runtime | Freeze real predictions and metrics |
| PRISM/LoRA/DAMA training | **Not run** | No real training run or trained checkpoint | Implement compatible arms after base run |
| PRISM quality improvement | **Not established** | No paired PRISM checkpoint vs base/LoRA results | 3-seed speaker-disjoint experiment and held-out TEST |
| Core/Edge deployment | **Not run** | No distilled/quantized PRISM checkpoint | Only after Core wins a quality/latency trade-off |

A subjective summary is that the **experiment design and software safety rails are much further along than the science result**. It would be misleading to say that we are “90% of the way to beating Sarvam/Gemini.” We are closer to a properly controlled first adaptation experiment than to a competitive trained model.

## 6. Most efficient next execution sequence

1. Complete the Mozilla Data Collective account setup and personally accept the Hindi Common Voice release terms.
2. Download only the Hindi 28.0 archive first. Do not start with the 24.86 GB Bengali archive.
3. Run the local staging script with a pilot cap (for example, 1,000 clips and a per-speaker cap) to verify audio decoding, HMAC grouping and manifest integrity.
4. On a free, network-enabled CPU environment, pin and load the public OmniASR 300M CTC model; run a small frozen-base smoke test. If memory/time is inadequate, use a smaller public CTC model only as a separately labelled smoke test, not as the target architecture.
5. Expand the Hindi base evaluation, then stage Assamese/Odia and Bengali in separate, versioned runs.
6. Add ordinary LoRA and a faithful SumRA reconstruction first. Add DAMA's depth prior as a separately toggled arm. Add residual sampling, teacher consensus and CTC-KD only as ablations with a frozen DEV policy.
7. Open held-out TEST once after all choices freeze. Report language-level WER/CER, grapheme CER, speaker-grouped confidence intervals, trainable parameters, peak memory, throughput, p50/p95 latency and real-time factor.
8. Consider Edge INT8 or dynamic skipping only after a measured Core checkpoint exists.

## 7. Hard rules retained

- $0 compute spend: no paid HF Jobs, rented GPUs or paid APIs.
- No accepting gated terms, Mozilla terms or account data-sharing terms on the operator's behalf.
- No training on held-out TEST; no teacher calls on TEST.
- No speaker identification, voice cloning or dataset re-hosting/re-sharing.
- No PR merge or main modification without explicit authorization.
- No real WER/CER, model superiority or production claim from synthetic tests.

