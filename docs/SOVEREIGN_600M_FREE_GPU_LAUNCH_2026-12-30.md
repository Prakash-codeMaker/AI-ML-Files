# SOVEREIGN 600M — free GPU launch handoff

**Checked:** 30 December 2026  
**Purpose:** Run the already prepared, bounded IndicConformer-600M FLEURS14 GPU smoke using a free Kaggle notebook session.  
**Status:** Notebook and data pipeline are prepared; no GPU fine-tuning has been run.

## What this run will and will not prove

The existing notebook performs a bounded engineering smoke, not frontier-quality training:

- Base: pinned official AI4Bharat IndicConformer-600M hybrid RNNT/CTC checkpoint.
- Data: pinned FLEURS TRAIN and VALIDATION, 14 language configurations.
- Sample: 100 TRAIN and 20 DEV clips per language (1,400 TRAIN / 280 DEV).
- Training: encoder frozen; 100 optimizer updates; batch size 1; gradient accumulation 16; learning rate 1e-5; one GPU.
- Evaluation: untouched-base DEV WER before updates, then best adapted DEV WER on the same fixed DEV sample.
- Publisher TEST is never opened.
- The notebook exports only the candidate checkpoint and aggregate numerical report. Temporary audio, transcripts, manifests, downloaded base checkpoint and caches are deleted from the runtime.

A successful run proves that the pinned 600M stack can complete a bounded GPU adaptation and save a candidate. It does **not** prove a quality win, speaker-disjoint robustness, conversational performance or superiority over Sarvam/Gemini/Telegram. The 14-language FLEURS smoke is a separate engineering track from the four-language natural-speech programme.

## Exact launch — no Kaggle API token required

1. Open [Kaggle Notebooks](https://www.kaggle.com/code) and sign in to the account that owns the free GPU quota.
2. Create a new notebook and use **File → Import Notebook / Load from URL**.
3. Paste this raw notebook URL:

   https://raw.githubusercontent.com/Prakash-codeMaker/AI-ML-Files/sovereign-frontier-research-2026-12-29/experiments/kaggle_free_gpu_fleurs14_600m_smoke.ipynb

4. In notebook Settings, choose **Accelerator → GPU T4 ×2**. The notebook uses GPU 0 only and stops unless one visible GPU has at least 14 GB VRAM. Enable Internet so it can download the pinned public source/checkpoint and FLEURS data.
5. Run **Save Version → Save & Run All**. Stop if Kaggle offers a paid resource, reports no GPU, reports insufficient quota, or the environment fails the disk/VRAM preflight. Do not switch to paid compute.
6. On success, download these output files and attach them to the SOVEREIGN project conversation:
   - `SOVEREIGN-FLEURS14-hybrid-candidate.nemo`
   - `training_summary.json`
   - or `SOVEREIGN-FLEURS14-600M-GPU-SMOKE.tar.gz`

No Kaggle API key or GitHub secret is needed for this manual import/run. The missing Kaggle API credential blocks unattended GitHub-to-Kaggle dispatch only.

## Verified constraints

- Kaggle staff announced that P100 was retired on **15 September 2026** and identified T4×2 as the remaining standard notebook accelerator option: https://www.kaggle.com/product-announcements/735239
- NVIDIA's December 2026 Kaggle notebook guide documents choosing GPU T4×2 and warns that starting a GPU session consumes the user's Kaggle quota: https://docs.nvidia.com/datascience/deployment/26.12/platforms/kaggle/
- The Kaggle notebook documentation describes notebook session/runtime limits and GPU availability: https://www.kaggle.com/docs/notebooks
- Hugging Face Jobs is not a free fallback: it requires a positive compute-credit balance and bills by the minute: https://huggingface.co/docs/hub/jobs-pricing
- No connected Kaggle browser sign-in or active HF Job is currently available to this execution. No paid HF Job was started, no GPU quota was consumed, and no payment or wallet top-up was made.

## Prepared implementation

- Kaggle notebook: `experiments/kaggle_free_gpu_fleurs14_600m_smoke.ipynb`
- Provider-neutral notebook: `experiments/portable_gpu_fleurs14_600m_smoke.ipynb`
- Guarded runner: `experiments/train_fleurs14_hybrid_pilot.py`
- Free-compute assessment: `docs/SOVEREIGN_FREE_COMPUTE_EXECUTION_OPTIONS_2026-12-29.md`
- Research PR #4: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/4

## Next scientific gate after the smoke

Do not promote the smoke checkpoint. First inspect the summary and checkpoint hash, reproduce the base-vs-adapted DEV comparison, then move to a lawful, speaker-disjoint natural-speech TRAIN/DEV corpus. Require per-language WER/CER, speaker-cluster uncertainty and no material language regressions before any competitive claim. The compact Zapformer/TDT student should be distilled only after a foundation model demonstrates a real held-out quality improvement.
