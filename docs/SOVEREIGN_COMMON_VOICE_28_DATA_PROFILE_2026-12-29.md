# SOVEREIGN Common Voice 28 data profile (29 December 2026)

This profile records the public Mozilla Data Collective metadata reviewed for
the four-language SOVEREIGN pilot. It is a data-planning document, not evidence
that the archives were downloaded, terms were accepted, or any audio was staged.

## Scripted Speech v28.0

Release: `cv-corpus-28.0-2026-12-04`, published as individual locale releases.

| Language | Clips | Total recorded hours | Validated hours | Speakers |
|---|---:|---:|---:|---:|
| Assamese | 4,775 | 7.76 | 2.87 | 57 |
| Bengali | 1,052,649 | 1,278.32 | 49.31 | 23,026 |
| Hindi | 19,118 | 26.84 | 15.33 | 491 |
| Odia | 24,248 | 37.31 | 2.82 | 166 |

Sources:
- Assamese: https://mozilladatacollective.com/datasets/cmxnuhwcn006w07o0jhw371t0
- Bengali: https://mozilladatacollective.com/datasets/cmxnx10l300fv07o00x3agpve
- Hindi: https://mozilladatacollective.com/datasets/cmxnvf0jj00a107o0f9rcrwis
- Odia: https://mozilladatacollective.com/datasets/cmxnvg4oh00a707o0x782atby
- Release overview: https://community.mozilladatacollective.com/common-voice-v28/

### Interpretation

The source is strongly imbalanced. Bengali has about 1,278 recorded hours,
while Assamese, Hindi and Odia have under 38 hours each. More importantly, the
validated portion is only 2.87 hours in Assamese and 2.82 hours in Odia.
Training should therefore not use raw clip-count or raw-hours proportional
sampling across languages. Every training recipe must report per-language
speaker counts, validated hours, hours actually sampled, and effective language
weights. Evaluation must keep per-language results visible and macro-average
languages, not just aggregate clips.

Common Voice v28 is scripted/read speech. It is appropriate for a speaker-safe
read-speech baseline and supervised adaptation, but it cannot substitute for
conversational or extempore speech.

## Spontaneous Speech v6.0

The Common Voice Spontaneous Speech v6 release covers 89 languages overall.
The Bengali release currently surfaced in this review contains only 22 clips
from two speakers, 0.25 hours recorded, and zero validated clips. One clip is
transcribed but pending validation; 21 are not transcribed. Its split counts
are zero for train, dev and test, with all 22 unassigned.

Source:
https://mozilladatacollective.com/datasets/cmxnwe11o00dd07o0sbvawb6l

Index searches in this review did not return matching v6 release pages for
Assamese, Hindi or Odia. This is a search result, not proof that no other
collection exists. The Bengali v6 release is too small and insufficiently
transcribed for a benchmark or training set.

## Licence and handling requirements

The locale releases are labelled CC0-1.0. Their datasheets also state important
restrictions: do not attempt to determine contributors' identities, do not
clone or imitate a contributor's voice, and do not re-host or re-share the
dataset. Review the current Mozilla Data Collective release terms before
downloading or using any release. SOVEREIGN's staging script requires an
operator confirmation flag and does not accept terms on anyone's behalf.

The existing `sovereign_speech_lab/stage_common_voice_v28.py` path is designed
to read publisher TRAIN only, derive opaque contributor HMAC grouping keys,
and create internal speaker-disjoint TRAIN/DEV/held-out TEST groups. It does
not open publisher DEV or TEST. Do not change those safeguards merely to
increase sample count.

## Recommended data strategy

1. Use v28 for the four-language speaker-disjoint *read-speech* benchmark, with
   language-balanced sampling and explicit minimum speaker/clip requirements.
2. Keep the 22 languages' per-language metrics and macro scores as first-class
   release gates. Never allow Bengali's volume to hide an Assamese or Odia
   regression.
3. Treat the very small validated Assamese and Odia subsets as a data limitation.
   Report uncertainty and seek more properly consented, transcribed material.
4. Obtain natural-speech data through a dataset whose release terms and
   contributor consent explicitly permit the intended ASR work, or commission
   community-collected recordings with documented consent and transcription
   review. Do not assume the scripted v28 archive supplies conversational speech.
5. IndicVoices remains a high-priority natural-speech candidate: its public card
   reports 23.7K hours total, 11.2K transcribed hours, 51K speakers, 22
   languages, and substantial extempore/conversational audio. It is CC-BY-4.0
   and gated; the account holder must review and accept its terms personally
   before any access or staging.

IndicVoices source:
https://huggingface.co/datasets/ai4bharat/IndicVoices

## Status

- Public metadata reviewed: yes.
- Audio archives downloaded or unpacked: no.
- Mozilla Data Collective terms accepted by SOVEREIGN tooling: no.
- TRAIN/DEV/TEST manifests produced from this profile: no.
- Any claim of conversational quality from Common Voice v28: no.
