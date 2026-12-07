# Engineering Design Decisions

This document captures the rationale behind key modeling, data, training, memory, and operational decisions in **SLM-SMS**, including real bugs discovered during development and their measurable impact.

---

## 1. Why a 4B Small Language Model (`Qwen/Qwen3.5-4B`) Instead of Regex or 70B+ APIs?

| Approach | Accuracy on Unseen Indian SMS Phrasing | Privacy & Cost | Tail Latency & Offline Hosting |
|---|---|---|---|
| **Regex / Rules Only** | Brittle on multi-line layouts, P2P names vs merchants, negated/failed debits, and noisy spacing | 100% local, zero GPU | Sub-millisecond |
| **Frontier 70B+ Hosted API** | High, but external API hop exposes sensitive banking/OTP SMS PII | Ongoing per-token API cost + third-party PII compliance risk | Network dependent |
| **Fine-Tuned `Qwen/Qwen3.5-4B` (4-bit QLoRA)** | Learns schema semantics, negation (`failed`), Indian lakh numbers, and phishing nuance after modest LoRA adaptation | **100% self-hosted**, zero external data leakage, runs on 16 GiB MPS or single T4/L4 GPU | Fast, deterministic single/micro-batched JSON inference + regex safety net |

`Qwen/Qwen3.5-4B` strikes the sweet spot between multilingual/domain comprehension and single-device feasibility. Alternatives (`Qwen/Qwen3.5-2B`, `0.8B`, `9B`, and `Qwen2.5`) remain first-class options in [`config/train_config.yaml`](../config/train_config.yaml).

---

## 2. Why `4-bit NF4 QLoRA` Over Full Fine-Tuning or Default 16-bit LoRA?

- **Memory Footprint:** Full fine-tuning of a 4B model in FP16 + 32-bit AdamW states + gradients exceeds `16 GiB` unified memory/VRAM quickly. Freezing base weights in **4-bit NormalFloat (`nf4`)** with nested **double quantization (`double_quant: true`)** cuts base weight memory roughly `4x` while keeping active LoRA adapter gradients in compute precision (`float16`/`bfloat16`).
- **Fail-Fast Validation:** [`validate_quantization_support()`](../src/slm_sms/models/model_loader.py) verifies `bitsandbytes` device support before loading gigabytes of weights instead of silently falling back to unquantized precision and crashing mid-epoch.
- **Explicit Override Precedence:** CLI flags (`--mode`, `--4bit`, `--8bit`, `--qlora-bits`) strictly override YAML (`config/train_config.yaml`), which overrides environment variables (`SLM_TUNING_MODE`), avoiding hidden stale flags.

---

## 3. Why `target_modules: "all-linear"` for Qwen3.5 Hybrid Models?

Earlier tutorials often configure LoRA on `["q_proj", "v_proj"]` only. For **Qwen3.5**, that misses **75% of sequence-mixing layers**:

- Qwen3.5-4B has `32` layers arranged in a `3:1` pattern: **`24` GatedDeltaNet linear-attention layers** + **`8` full Grouped-Query Attention (GQA) layers**, plus `32` SwiGLU MLPs.
- GatedDeltaNet layers do **not** use `q_proj`/`v_proj`—they use `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, and `out_proj`.
- Setting [`get_lora_config()`](../src/slm_sms/models/model_loader.py) default to **`target_modules: "all-linear"`** adapts all **12 projection types** across attention, GatedDeltaNet, and MLP blocks (`248` linear layers / `32,464,896` trainable parameters at `r=16`) while automatically keeping the shared embedding/`lm_head` untouched.

---

## 4. Completion-Only Loss (`completion_only_loss=True`) & Label Consistency

### The Problem Observed in Early Training
Early training runs converged slowly and plateaued near **`84.8%` `eval_mean_token_accuracy`** (`eval_loss = 0.4044`) even though the model already understood SMS text. Two root causes were uncovered:

1. **Full-sequence loss dilution (`~54%` wasted loss on prompt tokens):**
   - In `trl 1.18.2`, passing conversational `messages` directly causes `SFTTrainer` to default `completion_only_loss=False`, computing cross-entropy over the **system prompt + random SMS user tokens** (random 12-digit UTRs, timestamps, account digits, rupee amounts) rather than only the assistant JSON response.
   - [`SMSTrainingPipeline._to_completion_only_dataset()`](../src/slm_sms/training/trainer.py) converts `messages` into `prompt` (rendered with `add_generation_prompt=True, enable_thinking=False`) + `completion` (compact JSON string without manually appending `<|im_end|>` so TRL adds exactly one EOS/turn token). That masks **100% of prompt tokens with `-100`**, matches the exact chat string byte-for-byte with zero boundary mismatch warnings, and focuses all gradient updates on schema generation.
2. **Unobservable synthetic label noise:**
   - Earlier synthetic templates sometimes omitted `reference_id`, `date_time`, `balance`, or `account` in the SMS text while still populating them in ground-truth JSON, forcing the model to hallucinate digits or take unavoidable loss penalties.
   - [`IndianSMSGenerator`](../src/slm_sms/data/generator.py) now pairs every template strictly with only the optional fields actually present in the SMS text (verified by unit tests across hundreds of samples).

### Measured Before vs After Improvement
From saved training metadata on disk ([`run_metadata.json`](../output/qwen-sms-qlora/runs/20261205_121713/run_metadata.json) vs pre-fix run):

| Metric | Pre-Fix (Full-Sequence Loss + Noisy Labels) | Post-Fix (`completion_only_loss=True` + Clean Labels + 2 Epochs) |
|---|---|---|
| `eval_loss` | `0.4044` | **`0.0173`** |
| `eval_mean_token_accuracy` | `0.8481` (`84.8%`) | **`0.9959` (`99.59%`)** |
| `eval_entropy` | `0.4205` | **`0.0091`** |

---

## 5. Explicitly Disabling Qwen3.5 Reasoning (`enable_thinking=False`)

### Why Eval Parsed `0/50` Valid JSON Before the Fix
Qwen3.5 ships with a chat template that emits an open `<think>\n` reasoning block by default when `enable_thinking` is omitted (`True`):

```text
<|im_start|>assistant
<think>
Thinking Process:
1. Analyze the SMS...  (consumes all max_new_tokens=128!)
```

With `max_new_tokens=128`, the base/adapted model spent its entire token budget inside `<think>...</think>` reasoning before writing `{...}`, causing `SMSEntity.from_raw_text()` to fail on **50/50** samples (`overall_score: 0.7578` solely from regex fallback).

### The Fix
- **Consistent prompt rendering across train & inference:** Both [`_to_completion_only_dataset()`](../src/slm_sms/training/trainer.py) and [`SMSExtractorEngine.format_prompt()`](../src/slm_sms/inference/engine.py) pass `enable_thinking=False` (with graceful `TypeError` fallback for older/non-Qwen tokenizers), rendering an empty closed block `<think>\n\n</think>\n\n` so generation begins immediately with `{...}`.
- **Defensive parser:** [`SMSEntity.from_raw_text()`](../src/slm_sms/data/schema.py) strips `<think>...</think>` blocks and markdown fences, then uses `json.JSONDecoder().raw_decode()` to extract valid JSON objects reliably.
- **Outcome:** On the 50-sample evaluation after aligning prompts, valid JSON jumped from `0/50` to **`50/50` (`json_validity_rate: 1.0`, `overall_score: 0.9869`)**.

---

## 6. Designing the Corpus for Real Production SMS

Scoring `98%+` on random train/test splits from 29 fixed templates proves template memorization, not real-world generalization. To prepare the pipeline for production traffic:

1. **All 8 Schema Classes (`info` Added):** Added [`generate_info_sample()`](../src/slm_sms/data/generator.py) for failed/declined debit attempts (`"Transaction ... FAILED. No amount debited."`), AutoPay/e-Mandate pre-debit alerts (`"will be debited on..."`), limit enhancements, cheque alerts, balance enquiries, and FASTag low-balance notices so non-completed transactions aren't mislabeled as `debit`.
2. **Surface-Form Realism:** Added DLT `-S`/`-T` suffixes, multi-line bank SMS, P2P transfers, wallet loads, international currency spends (`USD`, `EUR`, `GBP`, `AED`, `SGD`), terse whole-rupee notation (`Rs.500/-`), and modern phishing templates (KYC/PAN block, parcel/customs fee, utility disconnection).
3. **Template-Disjoint Validation (`holdout_eval_templates=True`):** Reserves unseen sentence structures for `validation` and `test` and deduplicates across splits so validation loss reflects unseen phrasing generalization.
4. **Real Log Ingestion (`load_real_sms_records`):** Real `.jsonl`/`.json`/`.csv` annotations are validated against `SMSEntity`, split across `train`/`val`/`test`, and deduplicated against synthetic samples before blending.
5. **Sequence Budget (`max_length: 512`):** Increased from `256` to `512` in [`config/train_config.yaml`](../config/train_config.yaml) so real multi-line bank SMS + system prompt + full JSON never truncate mid-completion.

---

## 7. Memory Safety on 16 GiB Apple Silicon (MPS) & Single-GPU Servers

- **Trainer Cleanup:** `SMSTrainingPipeline.train()` explicitly frees `trainer` (`del trainer` + `clear_device_cache()`) once checkpoints and metrics finish saving, releasing AdamW state buffers immediately. It also disables `dataloader_pin_memory` on MPS.
- **Micro-Batched Inference & Adaptive OOM Backoff:** Sending 50 prompts simultaneously in `extract_batch()` on `Qwen/Qwen3.5-4B` (`float16` ~8.5 GiB weights) exhausts 16 GiB unified memory due to simultaneous KV + GatedDeltaNet recurrent buffers. `extract_batch()` now defaults to micro-batches of **`2` on MPS** (`8` on CUDA/CPU), runs under `torch.inference_mode()`, explicitly deletes intermediate `inputs`/`outputs` tensors, flushes caches between chunks, and catches out-of-memory errors to transparently retry `batch_size=1`.
- **Clean Lifecycle Hooks:** Both `SMSTrainingPipeline` and `SMSExtractorEngine` expose `.release()`, and the Jupyter notebook concludes with Section 10 to unload references, clear IPython `Out`/`_oh` caches, flush OpenTelemetry, and empty MPS/CUDA allocators.
- **Gunicorn Worker Sizing:** [`gunicorn.conf.py`](../gunicorn.conf.py) keeps `workers = 1` per GPU/node because multi-worker pre-forking duplicates multi-GB weights in memory and risks pre-fork OTel background thread corruption. Horizontal scaling happens across containers/pods rather than worker forks.

---

## 8. Fixing Evaluation Blind Spots

[`compute_extraction_metrics()`](../src/slm_sms/training/metrics.py) was hardened in two critical ways:
1. **Unconditional Field Denominators:** Ground-truth totals (`amount_total`, `merchant_total`, `account_total`, etc.) are counted across **all** test samples—not only valid-JSON predictions—so invalid JSON cannot inflate per-field accuracy scores.
2. **Strict Merchant Matching & Expanded Coverage:** Fixed boolean precedence + empty-string substring matching (`gt.merchant = "-"` previously matched `"" in ""`), and added `reference_id_accuracy`, `date_time_accuracy`, `otp_accuracy`, `currency_accuracy`, and `per_type_accuracy`.
