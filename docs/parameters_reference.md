# Complete Parameter & Configuration Reference

This reference documents every configurable parameter across data generation, training, LoRA/QLoRA, inference, serving, OpenTelemetry, Pydantic schema, and evaluation metrics—along with tuning playbooks.

---

## 1. Data Generation & Real-Log Blending (`config/generation_config.yaml` & CLI)

Configured in [`config/generation_config.yaml`](../config/generation_config.yaml), [`scripts/generate_data.py`](../scripts/generate_data.py), [`cli.py`](../src/slm_sms/cli.py), and [`dataset.py`](../src/slm_sms/data/dataset.py):

| Parameter | Default | Description & Impact |
|---|---|---|
| `dataset.samples` (`--samples`, `-n`) | `2000` | Total synthetic samples across train/val/test. For `Qwen3.5-4B`, `1,500–2,500` diverse samples balance coverage vs epoch time. |
| `dataset.val_split` (`--val-split`) | `0.10` (`200`) | Fraction held out for SFTTrainer validation loss checkpoints. Keeping val around `150–250` rows avoids slow eval bottlenecks on MPS. |
| `dataset.test_split` (`--test-split`) | `0.10` (`200`) | Fraction reserved exclusively for final `evaluate` benchmarking. |
| `dataset.seed` (`--seed`) | `42` | Isolated `random.Random(seed)` seed for deterministic generation and shuffling. |
| `dataset.output_dir` (`--output-dir`, `-o`) | `./data` | Target folder receiving `train.jsonl`, `val.jsonl`, and `test.jsonl`. |
| `dataset.holdout_eval_templates` (`--holdout-templates`) | `true` | Splits each category's templates so `validation`/`test` evaluate on **unseen phrasing structures** rather than training template memorization. |
| `dataset.real_data_path` (`--real-data`, `REAL_DATA=`) | `null` | Optional path to anonymized real SMS annotations (`.jsonl`, `.json`, or `.csv`). Validated against `SMSEntity`, split across `train`/`val`/`test`, and deduplicated against synthetic samples. |
| `distribution.debit_ratio` | `0.42` | Weight for debit alerts (UPI, card POS, P2P, ATM WDL, wallet load, FX spend, EMI/NACH). |
| `distribution.credit_refund_ratio` | `0.18` | Combined weight for salary, inward NEFT/IMPS/UPI, cashback credits, and order refunds/reversals. |
| `distribution.otp_ratio` | `0.13` | Weight for 4- & 6-digit transaction, login, delivery, and Aadhaar OTP SMS. |
| `distribution.bill_ratio` | `0.08` | Weight for credit card statements and electricity/gas/telecom bills. |
| `distribution.info_ratio` | `0.11` | Weight for **non-completed/informational** SMS: failed/declined txns, AutoPay e-Mandate pre-debit alerts, balance enquiries, credit limit alerts, cheque clearing, FASTag warnings. |
| `distribution.spam_promo_ratio` | `0.08` | Weight for unsolicited promotional offers (`promo`) vs phishing/fraud (`spam`). |
| `min_class_fraction` (`generate_dataset` arg) | `0.02` | Fails fast (`ValueError`) if any generated SMS `type` falls below `2%` of total samples, guarding against rare-class starvation. |

---

## 2. Model, Quantization & LoRA Parameters (`config/train_config.yaml`)

Configured in [`config/train_config.yaml`](../config/train_config.yaml) and [`model_loader.py`](../src/slm_sms/models/model_loader.py):

### Base Model & Tuning Mode
| Parameter | Default | Options / Notes |
|---|---|---|
| `model.model_id` (`--model-id`, `-m`) | `Qwen/Qwen3.5-4B` | HF model ID or local path. Alternatives listed: `Qwen/Qwen3.5-2B`, `0.8B`, `9B`, `Qwen2.5-3B/1.5B-Instruct`. |
| `model.trust_remote_code` | `true` | Allows custom Hugging Face model/tokenizer template definitions (pair with `SLM_MODEL_REVISION` pinning in production). |
| `model.tuning_mode` (`--mode`) | `qlora` | `"qlora"` (quantized frozen base) or `"lora"` (16-bit/32-bit base). |
| `model.use_4bit` / `use_8bit` (`--4bit` / `--8bit`) | `null` | Optional overrides (`null` defers to `tuning_mode` + `qlora.bits`). Setting `--mode lora` rejects `--4bit`/`--8bit` explicitly. |

### QLoRA Settings (`qlora:`)
| Parameter | Default | Meaning & Impact |
|---|---|---|
| `bits` (`--qlora-bits`) | `4` | `4` (4-bit QLoRA, ~2–2.5 GB weights on 4B) or `8` (higher precision, ~4.5 GB). |
| `quant_type` (`--quant-type`) | `nf4` | `"nf4"` (NormalFloat4 — optimal for normally distributed LLM weights) vs `"fp4"`. |
| `double_quant` (`--double-quant`) | `true` | Quantizes per-block quantization scales a second time, saving ~0.37 bits/param with negligible accuracy impact. |
| `compute_dtype` (`--compute-dtype`) | `auto` | Precision used during matmuls: `auto` picks `bfloat16` on Ampere+ CUDA, `float16` on MPS/older CUDA, `float32` on CPU. |

### LoRA Settings (`lora:`)
| Parameter | Default | Formula / Practical Rule |
|---|---|---|
| `r` (`--lora-r`) | `16` | Matrix rank of `A` and `B`. Higher `r` (`32`, `64`) adds capacity for broader domains/languages at higher VRAM; `8–16` excels at schema extraction. |
| `lora_alpha` (`--lora-alpha`) | `32` | Adapter scaling numerator (`scale = lora_alpha / r = 32 / 16 = 2.0`). Usually set to `2 * r` or `1 * r`. |
| `lora_dropout` | `0.05` | Dropout on LoRA path (`0.05–0.1` helps prevent overfitting on small datasets `< 2,000` rows). |
| `target_modules` | `"all-linear"` | Adapts every linear projection in `GQA`, `GatedDeltaNet`, and `SwiGLU MLP` (`12` module types / `496` tensors in Qwen3.5-4B). Do **not** restrict to `q_proj, v_proj` on Qwen3.5. |

---

## 3. Training & Optimizer Parameters (`training:` in `config/train_config.yaml`)

| Parameter | Default | Math & Why It Matters |
|---|---|---|
| `num_train_epochs` (`--epochs`, `-e`) | `2` | Full passes over `train.jsonl`. `2` epochs on `1,600` samples updates weights smoothly without memorizing exact templates. |
| `per_device_train_batch_size` (`--batch-size`) | `1` | Micro-batch size per forward/backward pass. Keep `1` on 16 GiB RAM/VRAM to minimize activation memory; raise on `>=24–40 GB` GPUs. |
| `per_device_eval_batch_size` | `1` | Keeps validation pass memory footprint minimal. |
| `gradient_accumulation_steps` (`--grad-accum`) | `16` | Accumulates gradients over 16 micro-steps before one optimizer update. Effective batch size = `1 × 16 = 16`. Optimizer steps = `(train_samples / effective_batch) × epochs` (`(1600 / 16) × 2 = 200` steps). |
| `learning_rate` (`--lr`) | `2.0e-4` | AdamW peak LR (`optim="adamw_torch"`). LoRA tolerates `1e-4` to `3e-4` (roughly `10x` larger than full fine-tuning). |
| `warmup_ratio` | `0.05` | First `5%` of optimizer steps (`~10` steps out of `200`) linearly ramp LR from `0` -> `2e-4` to stabilize initial adapter gradients. |
| `weight_decay` | `0.01` | L2 regularization factor configured in training YAML (`training_args`/optimizer decay). |
| `max_length` (`--max-length`) | `512` | Max tokens (`prompt + completion`). Raised from `256` to `512` so multi-line production bank SMS + JSON completions never truncate. |
| `gradient_checkpointing` | `true` | Discards intermediate forward activations and recomputes them during backward pass (`activation_checkpointing` in newer TRL/Transformers with `use_reentrant=False`), cutting training memory substantially at `~20%` compute cost. |
| `completion_only_loss` | `true` | Converts `messages` -> `prompt` + `completion` (`enable_thinking=False`) and masks prompt tokens (`-100`). Essential for clean JSON convergence. |
| `load_best_model_at_end` | `true` | Restores the checkpoint with lowest validation `loss` at the end of training (`metric_for_best_model="loss"`). |
| `logging_steps` | `10` | Logs training loss and LR every `10` optimizer steps. |
| `eval_steps` | `50` | Evaluates & saves checkpoint every `50` steps (requires `save_steps == eval_steps` when `load_best_model_at_end=true`). |
| `save_total_limit` | `2` | Retains at most `2` intermediate `checkpoint-*` folders to keep disk usage bounded. |
| `output_dir` (`--output-dir`, `-o`) | `./output/qwen-sms-qlora` | Base output directory storing `runs/<run_id>/` and the `latest` symlink. |
| `versioned` (`--versioned/--no-versioned`) | `true` | Writes immutable timestamped/named runs under `runs/` instead of overwriting. |
| `description` (`--description`, `-D`) | *"Production-tuned..."* | Human-readable experiment note saved in `run_metadata.json` and printed by `slm-sms runs`. |
| `init_adapter_path` (`--init-adapter`, `-a`) | `null` | Warm-starts a **new** versioned run from an existing LoRA adapter (fresh optimizer). |
| `resume_from_checkpoint` (`--resume-from-checkpoint`, `-r`) | `null` | Exact mid-run continuation restoring optimizer, LR scheduler, and step counter from a `checkpoint-*` dir. |

---

## 4. Inference Engine, API Server & OpenTelemetry Settings

Configured in [`engine.py`](../src/slm_sms/inference/engine.py), [`server.py`](../src/slm_sms/inference/server.py), [`config.py`](../src/slm_sms/core/config.py), and [`gunicorn.conf.py`](../gunicorn.conf.py):

| Parameter / Env Var | Default | Role |
|---|---|---|
| `max_new_tokens` (`SLM_MAX_NEW_TOKENS`) | `128` | Maximum tokens generated per SMS. Compact `SMSEntity` JSON averages `~35–95` tokens; increase to `160–192` if extracting very long merchant strings. |
| `temperature` (`SLM_TEMPERATURE`) | `0.01` | Near-greedy deterministic sampling (`0` disables sampling completely for pure greedy decoding). |
| `top_p` (`SLM_TOP_P`) | `0.95` | Nucleus probability cutoff (active only when `temperature > 0`). |
| `enable_thinking` (`SMSExtractorEngine`) | `False` | Keeps Qwen3.5 thinking disabled (`<think>\n\n</think>\n\n`) so generation starts directly with `{`. |
| `batch_size` / `default_batch_size` (`extract_batch`) | Auto (`2` MPS / `8` CUDA & CPU) | Micro-batch chunk size. Larger chunks increase GPU throughput; smaller chunks avoid KV/state OOM on 16 GiB systems. Automatic backoff drops failing chunks to `1`. |
| `use_4bit` (`SMSExtractorEngine`) | `False` | Optional 4-bit inference loading for tight memory environments (`load_model(..., use_4bit=True)`). |
| `model_revision` (`SLM_MODEL_REVISION`) | `None` | Commit SHA pin on Hugging Face downloads for immutable production deploys. |
| `SLM_LAZY_LOAD` | `false` | Defers weight loading; `/health/live` stays `200` while `/health/ready` returns `503`. |
| `SLM_INFERENCE_THREADS` | `2` (`.env.example`: `1`) | Worker threads in FastAPI's `ThreadPoolExecutor` (`1` recommended per single GPU/MPS device). |
| `SLM_DRAIN_SECONDS` | `10` | In-flight request drain wait before `SIGTERM` shutdown (`gunicorn.conf.py` sets `graceful_timeout = drain + 5`). |
| `GUNICORN_WORKERS` / `TIMEOUT` | `1` / `120` | Always keep `1` worker per GPU/device to avoid duplicating base model weights in memory. |
| `SLM_OTEL_EXPORTER` / `SAMPLE_RATE` | Auto (`otlp` if endpoint set else `none`) / `1.0` | Controls OTLP/console export and head-based trace sampling rate (`0.0–1.0`). |

---

## 5. `SMSEntity` Schema & Evaluation Metrics (`metrics.py`)

### Output Schema Fields ([`schema.py`](../src/slm_sms/data/schema.py))
- `type`: One of `debit`, `credit`, `otp`, `bill`, `refund`, `promo`, `info`, `spam` (normalized lowercase).
- `amount` / `balance`: Float (normalizes `,`, `₹`, `Rs.`, `INR`, `USD`, `EUR`, `GBP`, `AED`, `SGD`, `/-`).
- `currency`: Normalized currency code (`Rs.`/`₹` -> `INR`, uppercase 3-letter FX code).
- `merchant`: Merchant name, VPA (`swiggy@axisbank`), P2P contact, bank, or utility provider.
- `account`: Masked trailing `3–6` digits normalized cleanly (`**4821`, `Card 4821 (Axis)` -> `"4821"`).
- `reference_id`, `date_time`, `otp`, `category`, `spam` (`bool`).

### Benchmark Metrics Formula ([`metrics.py`](../src/slm_sms/training/metrics.py))
- **Unconditional Denominators:** Every field denominator (`amount_total`, `merchant_total`, `account_total`, `reference_id_total`, `date_time_total`, `otp_total`, `currency_total`) counts across all ground-truth rows containing that field so malformed JSON outputs always penalize field accuracies.
- **Weighted `overall_score`:**
  $$\text{overall\_score} = 0.25 \cdot \text{json\_validity} + 0.25 \cdot \text{type\_acc} + 0.20 \cdot \text{amount\_acc} + 0.15 \cdot \text{merchant\_acc} + 0.15 \cdot \text{account\_acc}$$
- Also computes `reference_id_accuracy`, `date_time_accuracy`, `otp_accuracy`, `currency_accuracy`, `spam_precision`, `spam_recall`, `spam_f1`, and `per_type_accuracy`.

---

## 6. Quick Tuning & Troubleshooting Playbooks

| Symptom | Likely Cause | Parameter / Action to Change |
|---|---|---|
| `eval_mean_token_accuracy` stalls around `~85%` | Training loss computed over prompt tokens instead of assistant JSON | Ensure `completion_only_loss: true` in `train_config.yaml` and clean observable ground-truth labels. |
| Model outputs prose or `<think>` cuts off JSON (`fallback_used=True`) | `enable_thinking` defaulted to `True`, or `max_new_tokens` too short | Keep `enable_thinking=False` in `SMSExtractorEngine`; increase `SLM_MAX_NEW_TOKENS` (e.g., `160`). |
| Mid-JSON truncation during training on long bank SMS | `max_length` too short for `system + long SMS + JSON` | Keep `max_length: 512` in `config/train_config.yaml`. |
| Out of Memory (OOM) during batch evaluation / notebook Section 7 | Simultaneous batch tensor too large for 16 GiB unified memory, or lingering `pipeline` weights | Pass smaller `batch_size` (`1` or `2` on MPS), run `.release()` + `clear_device_cache()` between train & eval, or set `use_4bit=True`. |
| High synthetic test score (`99%`) but weak real SMS accuracy | Training & eval shared identical phrasing templates or omitted `info`/noisy formats | Keep `holdout_eval_templates: true`, add anonymized real SMS via `--real-data`, and check `per_type_accuracy`. |
| Training overfits early or forgets general formats | Too many epochs or high LR on tiny real set | Keep `num_train_epochs: 1–2`, `load_best_model_at_end: true`, `lora_dropout: 0.05–0.1`, or lower `learning_rate` to `1e-4`. |
