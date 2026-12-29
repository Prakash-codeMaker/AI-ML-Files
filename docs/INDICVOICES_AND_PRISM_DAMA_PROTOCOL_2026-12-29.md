## Public IndicVoices metadata verified (29 December 2026)

The current public dataset-card README metadata is pinned at commit
`c96f9088f138cf89d419da7e8e643e1f05c00a87`. The card exposes the following
config names and feature declarations for the four SOVEREIGN target languages:

| Config | Publisher train rows | Publisher valid rows |
|---|---:|---:|
| `assamese` | 469,187 | 5,062 |
| `bengali` | 335,367 | 4,009 |
| `hindi` | 445,160 | 5,530 |
| `odia` | 394,263 | 5,245 |

The public card declares these common features: `audio_filepath` (audio),
`text` (string), `duration` (float64), `lang` (string), `samples` (int64),
`verbatim`, `normalized`, `speaker_id`, `scenario`, `task_name`,
`gender`, `age_group`, `job_type`, `qualification`, `area`, `district`,
`state`, `occupation`, `verification_report`, `unsanitized_verbatim`
and `unsanitized_normalized` (the remaining fields are strings).

This verifies the public card's published metadata, not the schema returned by
an authenticated streaming read. After account-holder acceptance, run the
schema-inspection script for each config at the same immutable commit and
compare the returned fields before exporting any rows.

**Speaker-ID caution:** the card shows a `speaker_id` field in all four
configs, but does not state whether values are globally unique across configs,
or whether they are language-local. The protocol therefore does not select a
speaker scope automatically. Do not use a per-language scope unless the source
documentation confirms it; a global scope may conservatively conflate matching
IDs but still cannot prove cross-config identity where IDs are local.

The Hub connector still labels the repo gated and does not expose a dataset-row
preview/streaming action. The connected identity endpoint reports the account
as `PrakashCider`, but the displayed OAuth expiry is 28 December 2026; refresh
the connected Hugging Face authorization if row-level authenticated inspection
continues to fail. No data rows or audio were accessed in this metadata check.

# IndicVoices speaker-disjoint benchmark and PRISM–DAMA protocol

**Date:** 29 December 2026  
**Status:** protocol and split/audit tooling only; no IndicVoices data downloaded or model adapted.

## Why IndicVoices is the next evaluation lane

The official dataset card describes IndicVoices as natural and spontaneous speech with 23.7K hours across 22 languages and 51K speakers; 11.2K hours are transcribed. The card lists CC-BY-4.0 metadata, but the Hub currently requires the account holder to agree to share account information and accept the dataset access conditions before files can be read. The full-length audio is separately distributed in incremental v1–v5 archives. We have not downloaded any of these files.

Sources:
- Dataset card and access gate: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Dataset paper: https://arxiv.org/abs/2403.01926 (confirm the exact release citation and dataset revision before publication)

The Hub card shows a `valid` usage example. The available repository revision and its actual row schema must be inspected after the gate is accepted; this protocol does not assume that every export exposes a stable `speaker_id`, audio field, or official test split. The initial target languages are Assamese, Bengali, Hindi and Odia because a 2026 speaker-disjoint ASR study used those four languages and reported zero-shot IndicConformer-600M as its strongest in-domain reference. That study is an external result, not SOVEREIGN's score.

Source: https://aclanthology.org/2026.aacl-srw.38/

## Access and data-integrity gate

1. The account holder must review and accept the current Hugging Face dataset conditions. The assistant does not accept terms, download gated files, or attest rights for the user.
2. Inspect the accepted revision's feature schema and capture the immutable dataset commit SHA. Verify that the split/config names and speaker-ID semantics match the local export.
3. Inspect the accepted schema without iterating any records or decoding audio:

   ```bash
   python sovereign_speech_lab/inspect_indicvoices_schema.py \
     --config assamese --split valid \
     --revision <40-character-immutable-commit-sha> \
     --output reports/indicvoices_schema.json
   ```

   This prints feature names/types only. Run it for each language config and source split you intend to use. It does not bypass the Hub gate and reads no speaker values or audio.
4. Export a JSONL index with the required canonical fields:
   - `source_row_id`: globally unique row key; qualify by config if source IDs are local.
   - `source_split`: publisher `train` or `valid`.
   - `language`: language/config.
   - `speaker_id`: original dataset speaker key, kept local and never written to output manifests.
   - `audio_sha256`: hash of the exact decoded/stored waveform, with its representation documented.
   - `license` and `license_source`: the actual per-row/source-component licence and its provenance after review; do not assume the Hub card tag applies uniformly to every underlying component.
   - `text` (or one explicitly selected transcript field), plus optional `audio_path`, `duration_seconds`, and `scenario`.
4. The split tool requires the explicit `--confirm-terms-and-provenance` flag. Set it only after verifying the current access terms, attribution requirements and intended use. The flag records the operator's attestation; it does not grant rights.
5. Keep source audio and raw speaker IDs local. Output manifests contain SHA-256 pseudonyms for speaker groups and no raw speaker IDs.

## Speaker-disjoint partition rule

The splitter in `sovereign_speech_lab/indicvoices_speaker_split.py` follows a deliberately conservative policy:

- Keep publisher `train` rows for training.
- Find speakers present in both publisher `train` and `valid`; exclude their `valid` rows from all evaluation.
- Assign each remaining publisher-`valid` speaker to exactly one deterministic derived `dev` or `test` partition using a SHA-256 hash of dataset ID, seed and speaker key.
- All recordings from one speaker remain together, including a speaker represented in multiple languages when IDs are global.
- Reject missing speaker IDs, duplicate source row IDs, duplicate audio hashes, missing references and invalid hash formats.
- Write hashed speaker keys, split provenance and an audit report. An independent auditor reopens the three output manifests and checks speaker/audio/record ID isolation.

**Important:** `dev` and `test` are derived from the publisher's `valid` split. They are not an official publisher test split. Do not report them as such. If speaker IDs are not globally unique, the data owner must establish the correct scope before choosing `--speaker-scope language`; a language-local ID cannot detect cross-language identity leakage.

The script fails when any selected language lacks the minimum speaker coverage in train, derived dev or derived test. It does not silently relax the isolation rule. The input JSONL is a local export from the accepted dataset revision; this PR does not include data/audio or a gated downloader.

## Example after access and schema review

First export rows with the exact field mapping confirmed from the accepted revision, including the actual per-row `license` and `license_source`. Generate a private HMAC key (do not commit or upload it) and keep it in a secure secret store; use the same key for repeat runs so speaker pseudonyms remain stable:

```bash
export SOVEREIGN_SPEAKER_HMAC_KEY="$(openssl rand -hex 32)"
```

On Windows PowerShell:

```powershell
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$bytes = New-Object byte[] 32
$rng.GetBytes($bytes)
$env:SOVEREIGN_SPEAKER_HMAC_KEY = [BitConverter]::ToString($bytes).Replace("-", "")
$rng.Dispose()
```

Keep the same secret in a secure store for repeat runs. Never paste it into GitHub, manifests, issue comments or this chat.

Then run:

```bash
python sovereign_speech_lab/indicvoices_speaker_split.py \
  --input-jsonl data/indicvoices_export.jsonl \
  --output-dir data/indicvoices_speaker_splits \
  --dataset-revision <40-character-immutable-commit-sha> \
  --seed 20261229 \
  --test-fraction 0.5 \
  --speaker-scope <global-or-language-after-verification> \
  --reference-field <verified-transcript-field> \
  --confirm-terms-and-provenance
```

Independently re-audit the generated files:

```bash
python sovereign_speech_lab/audit_indicvoices_splits.py \
  --split-dir data/indicvoices_speaker_splits \
  --report reports/indicvoices_split_audit.json
```

Do not set `--speaker-scope language` unless the dataset documentation confirms IDs are only unique within language. If the actual schema lacks speaker IDs, stop: no row shuffle or filename heuristic can substitute for a speaker-disjoint split.

## PRISM method definition and source recovery

The recovered 0.2.8 research harness describes the intended full PRISM policy as adaptive rank allocation, language-conditioned routing, residual-informed sampling, calibrated/dynamic routing, a factorized blank/nonblank CTC distillation term, and optional teacher-consensus pseudo-labels with abstention. Its experiment matrix specifies fixed-rank, no-residual-sampler, no-KD, no-dynamic-routing and teacher-consensus ablations (E03–E07).

The 0.2.8 archive is a companion protocol/harness, not the original PRISM kernel. The exact SVD-summed adapter implementation and its tensor/initialization/optimizer details remain missing. See `docs/PRISM_SOURCE_RECOVERY_AUDIT_2026-12-29.md`. The PRISM arm must remain blocked until the exact source or a complete versioned mathematical specification is restored; the harness description alone is not enough to claim a faithful implementation.

## Controlled adaptation experiment

The matrix is `experiments/indicvoices_prism_dama_matrix.json`. It specifies these arms:

1. Frozen base checkpoint.
2. Full fine-tuning.
3. Uniform LoRA.
4. DAMA paper-aligned adaptation.
5. Original SOVEREIGN PRISM kernel.

For LoRA, DAMA and PRISM, the initial comparison target is 1.0% of backbone parameters trainable, with ±5% relative tolerance. The measured trainable parameter count must be recorded after module insertion; a rank value alone is not a proxy for the parameter budget. Full fine-tuning is the unconstrained reference arm.

The common contract requires three seeds, the same speaker partitions, immutable base model/tokenizer revisions, fixed reference field and normalization, identical audio preprocessing, the same effective batch size and update cap, and equal development-only hyperparameter search budgets. The test partition is opened only after every arm, checkpoint-selection rule and metric policy is frozen.

Primary metrics:
- Corpus-micro and language-macro WER.
- Grapheme-cluster CER (not only code-point CER).
- Per-language WER/CER and speaker-cluster bootstrap confidence intervals.
- Trainable parameters, peak RAM/VRAM, training time, model bytes, p50/p95 inference latency and RTF.

A data-efficiency curve should sample training speakers, not individual clips, at predeclared fractions (e.g. 5%, 10%, 25%, 50%, 100%). The same sampled speakers and clips must be used across methods and seeds. DEV drives selection; derived TEST is used once for the final locked comparison.

## DAMA is a serious comparator, not a new SOVEREIGN claim

The 2026 DAMA paper describes a U-shaped depth-adaptability pattern, a depth-aware rank schedule, SVD-based initialization and a basis-protected/frozen middle-layer component. It reports results on 18 low-resource languages across two benchmark datasets, including 80% fewer trainable parameters and a 29% error reduction under extreme data scarcity in its own experiments. These are the paper's results, not SOVEREIGN results.

Source: https://aclanthology.org/2026.findings-acl.827/

Do not implement only a heuristic rank schedule and call it a faithful DAMA reproduction. The exact paper-level rank schedule, SVD initialization and basis-protection mechanics must be transcribed, reviewed and frozen. A port to a different CTC backbone must be labelled a DAMA-inspired adaptation, not a reproduction on the paper's backbone.

## PRISM restoration requirement

The previously supplied G1.2, recovered G0.26 and G1.3.1 source archives were inspected. They contain the general SOVEREIGN training/evaluation pipeline but do not contain the described custom PRISM SVD-summed adapter kernel. The separate PRISM 0.2.6 archive is not present in the Library or mounted workspace. Therefore:

- The PRISM arm remains `blocked_missing_original_0_2_6_kernel`.
- No ordinary LoRA or guessed SVD adapter is relabelled PRISM.
- No PRISM training or accuracy claim is made.
- Restore the exact 0.2.6 source/kernel or a confirmed mathematical specification before implementation and comparison.

The candidate common CTC backbone `hf-audio/omniasr-ctc-300m-v2` is listed only as a candidate. Its immutable revision and compatibility with the original PRISM kernel must be confirmed before selecting it as the shared backbone. The matrix validator therefore reports a structurally valid protocol that is **not execution-ready**.

## Current blockers and cost

- IndicVoices acceptance and actual row schema: awaiting account-holder action.
- Dataset and model revisions: not yet frozen.
- Speaker-ID semantics: not yet verified from an accepted export.
- PRISM 0.2.6 kernel: missing.
- DAMA implementation: not yet reproduced/validated on a common backbone.
- No dataset downloads, model downloads, training jobs or paid API/GPU jobs were started for this milestone.
- Spend for this milestone: $0.

## What this milestone establishes

The data split builder, independent split auditor, research matrix and matrix validator make the next experiment reproducible and fail closed on missing identity/access/source requirements. Their synthetic tests establish software behavior only. They do not establish speech accuracy or a PRISM/DAMA performance result.


## Alternative data route: Common Voice 28.0 CC0 read-speech pilot

IndicVoices remains the preferred natural/spontaneous-speech research target, but its current Hugging Face gate is still an external dependency. A separate local route is now prepared with the four official Mozilla Common Voice Scripted Speech 28.0 releases:

| Locale | Release | Validated clips | Validated hours | Archive size |
|---|---|---:|---:|---:|
| Assamese (as) | [MDC release](https://mozilladatacollective.com/datasets/cmxnuhwcn006w07o0jhw371t0) | 1,766 | 2.87 | 161.98 MB |
| Bengali (bn) | [MDC release](https://mozilladatacollective.com/datasets/cmxnx10l300fv07o00x3agpve) | 40,607 | 49.31 | 24.86 GB |
| Hindi (hi) | [MDC release](https://mozilladatacollective.com/datasets/cmxnvf0jj00a107o0f9rcrwis) | 10,923 | 15.33 | 548.66 MB |
| Odia (or) | [MDC release](https://mozilladatacollective.com/datasets/cmxnvg4oh00a707o0x782atby) | 1,838 | 2.82 | 794.50 MB |

Publisher-reported total: 55,134 validated clips and 70.33 validated hours. This is **read speech**, not conversational/spontaneous speech. Bengali is a disproportionately large download; the recommended first smoke test is Hindi, followed by Assamese/Odia as smaller-language stress tests. These numbers describe the release datasheets, not data downloaded or staged by SOVEREIGN.

The dataset pages list CC0-1.0 and explicitly prohibit speaker identification, voice cloning/imitation and re-hosting/re-sharing. Mozilla Data Collective documentation requires an API credential and acceptance of the exact dataset terms before downloads. The account holder must do those steps personally. The project must not re-host or share the corpus or staged audio.

### Local staging

The new tool is sovereign_speech_lab/stage_common_voice_v28.py. It accepts the local extracted release root containing validated.tsv and clips/; it does not download or authenticate to MDC. Example after you have accepted the exact release terms and extracted the Hindi archive locally:

Windows PowerShell:

\`\`\`powershell
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$bytes = New-Object byte[] 32
$rng.GetBytes($bytes)
$env:SOVEREIGN_SPEAKER_HMAC_KEY = [BitConverter]::ToString($bytes).Replace("-", "")
$rng.Dispose()
python sovereign_speech_lab/stage_common_voice_v28.py --language-root hi="D:\datasets\cv28\hi" --output-root "D:\SOVEREIGN-local-data\cv28-pilot" --max-clips-per-language 1000 --max-clips-per-speaker 10 --confirm-mcd-terms-reviewed
\`\`\`

For all four prepared releases, repeat --language-root for as, bn, hi and or. Use the same private HMAC key for the combined run and future reproducible splits. Do not commit the key, source archives, audio, manifests or reports to GitHub.

The stager:
- uses the pre-existing opaque Common Voice client_id only as a grouping token; it does not identify a person;
- creates one global HMAC speaker pseudonym across locales so a shared opaque client token cannot leak between train/dev/test;
- ranks pilot selection deterministically rather than taking the first N TSV lines;
- converts local clips to mono 16 kHz PCM-16 WAV and hashes source and converted bytes;
- writes local train/dev/test manifests with no raw client ID or source clip path;
- requires explicit operator attestation of current terms and release restrictions.

CI currently exercises only synthetic fixtures. It has **not** downloaded a Common Voice archive or measured ASR quality.

