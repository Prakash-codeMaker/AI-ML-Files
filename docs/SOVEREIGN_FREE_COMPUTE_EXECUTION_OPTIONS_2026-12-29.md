# SOVEREIGN: free-compute execution options

**Checked:** 30 December 2026  
**Scope:** run the bounded IndicConformer-600M FLEURS14 fine-tuning smoke without requiring the project owner to disclose credentials or enable paid compute.

## Verified project readiness

- The pinned official IndicConformer 600M NeMo checkpoint has restored successfully in CPU CI. This verified checkpoint compatibility and synthetic forward passes; it did not train the model.
- The FLEURS14 data pipeline has completed two expanded successful smoke runs. Each staged **350 TRAIN clips and 70 DEV clips across 14 languages** (25/5 per language), approximately **1.1543 TRAIN hours + 0.2448 DEV hours**.
- The pipeline verified the publisher TEST split was not accessed or materialized, the historical exposure ledger was used, and TRAIN/DEV staged-audio SHA-256 overlap was zero.
- A real staging bug was found and fixed: sanitized sample IDs could collide and overwrite a staged WAV. Filenames now include a per-language ordinal, with a regression test.
- The training preflight currently passes **17/17 tests**. Both the Kaggle and provider-neutral notebooks have valid JSON and all nine code cells compile.
- The trainer now evaluates the untouched checkpoint on the same DEV set before fine-tuning and records baseline WER, best adapted WER and their delta.

**No optimizer update has yet been run on a GPU. No fine-tuned candidate checkpoint exists.** The completed GitHub Actions checks are CPU-only data and software validation.

## Provider choices

| Route | Hardware / free allowance | Fit for this experiment | What blocks unattended launch |
|---|---|---|---|
| **Lightning AI Academic — preferred free-credit route** | Lightning's current academic page says students receive 30 free credits (advertised as up to 80 GPU hours); standard T4 16 GB is listed at $0.55/hour. | Meets the notebook's 14 GB minimum. At the standard T4 rate, 30 credits correspond to about 54.5 GPU hours before other usage; interruptible pricing may stretch this. | Credits are account/eligibility dependent. Verify the actual balance in the dashboard before starting. Do not add a card or enable pay-as-you-go. The connected tools do not have a Lightning login/session to read that balance or start the Studio. |
| **Kaggle Notebooks** | Free GPU sessions; current standard option is T4 ×2. Session duration, availability and weekly quota are controlled by Kaggle. This notebook uses one GPU. | Good fit; notebook requests one visible GPU with at least 14 GB VRAM. | No Kaggle API credentials are configured in GitHub, and no signed-in browser profile is available to the automation. |
| **Google Colab Free** | Free GPU access when available; hardware and usage limits vary dynamically and are not guaranteed. | Good fit when a 16 GB or larger GPU is assigned. | Requires an authenticated Google session and a GPU allocation. Neither is available to this run. |
| **Hugging Face ZeroGPU Spaces** | Shared GPU with a short daily free quota (the free-user allowance is only minutes per day). | Useful for tiny inference or smoke checks, not a 100-update 600M fine-tuning run and not a persistent training environment. | The connected Hugging Face account has read-only repository scopes; it cannot create or configure a private training Space. |
| **Hugging Face Jobs** | Usage-based compute. Published T4 small pricing is approximately $0.40/hour; jobs require a positive compute-credit balance. | Technically possible with sufficient balance. | No free compute credit balance is verified. Do not launch a billable job without explicit budget approval. |
| **GitHub Actions standard hosted runners** | Free standard Linux CPU runners for eligible public repositories; no attached CUDA GPU. GPU larger runners are a paid organizational offering. | Useful for CI, data staging, tests and CPU inference. Not suitable for 600M GPU fine-tuning. | No free GPU runner is attached to this personal repository. |

## Recommended order

1. **First choice: Lightning AI Academic T4 Studio.** Its official academia page says students receive 30 free credits (up to 80 GPU hours). Verify the credit balance, select a T4, and stop if the dashboard shows no credits or any paid balance could be used. No card or pay-as-you-go should be enabled.
2. **Second choice: Kaggle free T4 ×2.** Import the Kaggle notebook, enable GPU and Internet, and run all cells. Use GPU 0 only.
3. **Third choice: Colab Free.** Open the provider-neutral notebook, select a free GPU runtime, and run all cells. Stop if Colab assigns no GPU or less than 14 GB VRAM.
4. **Use Hugging Face ZeroGPU only for a short inference sanity check**, not as the primary training plan.
5. Use CPU CI only for regression tests, split validation and CPU benchmarking.

The notebooks check the actual GPU and available disk before downloading the 600M checkpoint. They stop rather than silently switching to paid hardware or weakening the safeguards.

## Prepared launch files

- [Kaggle GPU notebook](../experiments/kaggle_free_gpu_fleurs14_600m_smoke.ipynb)
- [Provider-neutral GPU notebook for Colab, Kaggle or Lightning AI](../experiments/portable_gpu_fleurs14_600m_smoke.ipynb)
- [Guarded trainer](../experiments/train_fleurs14_hybrid_pilot.py)
- [Research PR #4](https://github.com/Prakash-codeMaker/AI-ML-Files/pull/4)
- [Successful expanded data-preflight run](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52585732308)
- [Latest training-preflight tests](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52586430260)

## Training protocol once a free GPU is available

The current notebook requests 100 optimizer updates, batch size 1, gradient accumulation 16, learning rate 1e-5, one GPU and a frozen acoustic encoder. It stages 100 TRAIN and 20 DEV clips per language (1,400 TRAIN + 280 DEV). The publisher TEST split is never read. It preserves the original 22-language checkpoint, packages only the candidate and numerical report, and removes temporary audio, transcripts, manifests and source checkpoint from the runtime.

The report includes baseline DEV WER before updates, best DEV WER after updates and the difference. A successful smoke is only an engineering result; it must not be described as an accuracy win or promoted without independent speaker-disjoint evaluation and all-22-language regression checks.

## Hard boundary

Without a signed-in Lightning/Kaggle/Google session, an agent cannot inspect a private credit balance or allocate that account's GPU session. Hugging Face Jobs require a positive credit balance and bill per minute; the connected account has no verified free job credit balance. The local runtime has CPU-only PyTorch and insufficient memory for this 600M fine-tune. This is an account boundary, not a code blocker. No credentials were requested or exposed, no payment was made, and no paid compute was started.
