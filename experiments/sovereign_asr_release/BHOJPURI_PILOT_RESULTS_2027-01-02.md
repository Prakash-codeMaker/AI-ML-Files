# Bhojpuri pilot export results — 2027-01-02

## Outcome

**Completed:** a reproducible 500-utterance export from the Bhojpuri split of `ai4bharat/Rural_Women_ASR_v2`.

- GitHub Actions run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53254770052
- Workflow artifact: `SOVEREIGN-Rural-Women-Bhojpuri-Pilot` (310,683,757 bytes; one-day retention)
- Dataset split: `Bhojpuri`
- Dataset license: CC-BY-4.0
- Selected transcript field: `verbatim`
- Target model language code: `bho`
- Accepted utterances: 500
- Rejected rows: 1 (empty `verbatim` transcript)
- Distinct speaker IDs: 214
- Total duration: 1.1989 hours
- WAV files: 500, every file present and a valid RIFF/WAV container
- Manifest links: 500/500 resolved
- SHA-256 checks: 500/500 passed; the ID/file stem includes the first 20 hex characters of the audio hash

## Coverage in the exported pilot

| District | Utterances |
|---|---:|
| Bhadohi | 125 |
| Bhojpur | 131 |
| Buxar | 66 |
| Jaunpur | 52 |
| Mirzapur | 126 |
| **Total** | **500** |

| Scenario | Utterances |
|---|---:|
| Extempore | 440 |
| Read | 60 |
| **Total** | **500** |

The stream used a fixed seed (20270102) and a 5,000-row shuffle buffer. This produced a more geographically and speaker-diverse pilot than taking the first 500 consecutive examples. It is still a small development pilot, not a representative estimate for every Bhojpuri dialect or district.

## Files in the pilot archive

- `manifest.jsonl`: itdb-compatible manifest with relative audio path, transcript, `lang=bho`, `speaker_id`, and duration.
- `audio/*.wav`: 500 source recordings.
- `inventory.json`: dataset, transcript-field, license, counts, hours and coverage summary.
- `rejects.csv`: one skipped empty-transcript row.
- `ATTRIBUTION.txt`: dataset source, CC-BY-4.0 notice and required paper citation.

## Verification and limitations

The GitHub Actions job completed successfully. Its runner verified row counts, paths, audio containers, SHA-256 identities, and the archive-size ceiling before uploading the artifact. A Python native-extension shutdown abort occurred after the exporter had written all data; the workflow independently validated every output before accepting the export and creating the archive.

This pilot has **not** been passed through the official Core `itdb` data-QA/attestation gates, and it has **not** been used to train or fine-tune model weights. The official Core tokenizer/checkpoint is gated and its terms/base-model conditions must be accepted and reviewed before a Core training run. No GPU or hosted ASR API was used for this export.

## Source and attribution

AI4Bharat, *Rural Women ASR Dataset v2*:
https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2

Joshi et al. (2025), *Recognizing Every Voice: Towards Inclusive ASR for Rural Bhojpuri Women*:
https://arxiv.org/abs/2506.09653

License: Creative Commons Attribution 4.0 International (CC BY 4.0). Keep the attribution file with the dataset and cite the paper when using this corpus.
