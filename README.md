# 🇮🇳 SLM-SMS: Indian SMS Entity Extraction & Fine-Tuning

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](https://python.org)
[![uv](https://img.shields.io/badge/Managed%20by-uv-DE5FE9.svg?logo=astral&logoColor=white)](https://github.com/astral-sh/uv)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers%20%7C%20PEFT%20%7C%20TRL-FFD21E.svg?logo=huggingface&logoColor=black)](https://huggingface.co)
[![FastAPI](https://img.shields.io/badge/FastAPI-Microservice-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

An end-to-end Small Language Model (SLM) pipeline to fine-tune **Qwen3.5 4B** (with **Qwen3.5 2B/0.8B/9B** and **Qwen2.5** support) for structured JSON entity extraction from real Indian SMS messages—covering banking debits/credits, UPI/P2P transfers, wallets, international card spends, OTPs, utility/card bills, informational/failed-transaction alerts (`info`), and spam/phishing detection.

Includes **both** an interactive **Jupyter Notebook** and a production-ready **Python package, CLI, and FastAPI/Gunicorn microservice**.

---

## 📌 Table of Contents

- [Documentation & Learning Guides](#-documentation--learning-guides)
- [Architecture Overview](#️-architecture-overview)
- [Key Features](#-key-features)
- [Project Directory Structure](#-project-directory-structure)
- [Quickstart with UV](#-quickstart-with-uv)
- [Configuration & Environment Variables](#️-configuration--environment-variables)
- [Indian SMS Corpus Generator & Real Logs](#-indian-sms-corpus-generator--real-logs)
- [Model Fine-Tuning Pipeline](#-model-fine-tuning-pipeline)
- [Evaluation & Benchmarking](#-evaluation--benchmarking)
- [Interactive Jupyter Notebook](#-interactive-jupyter-notebook)
- [Single SMS CLI Inference](#-single-sms-cli-inference)
- [Production Serving with FastAPI & Gunicorn](#-production-serving-with-fastapi--gunicorn)
- [Observability (OpenTelemetry)](#-observability-opentelemetry)
- [LoRA Weight Merging & Export](#-lora-weight-merging--export)
- [Testing, Coverage, Linting & Load Testing](#-testing-coverage-linting--load-testing)

---

## 📚 Documentation & Learning Guides

Looking to understand **how everything works under the hood** or tune the pipeline cleanly? Read the deep-dive guides in [`docs/`](docs/README.md):

| Guide | What You Will Learn |
|-------|---------------------|
| [**Docs Index & Learning Path**](docs/README.md) | Recommended reading order for learners, ML engineers, and operators |
| [**Solution Architecture**](docs/solution_architecture.md) | End-to-end data, training, inference, serving, OpenTelemetry, and memory-safety architecture |
| [**Engineering Design Decisions**](docs/design_decisions.md) | Why Qwen3.5-4B, QLoRA `all-linear`, `completion_only_loss`, `enable_thinking=False`, template holdouts, and micro-batch OOM backoff |
| [**Understanding the LLM & Qwen3.5 Architecture**](docs/llm_architecture_guide.md) | Transformers, Qwen3.5's 3:1 GatedDeltaNet + GQA hybrid architecture, chat templates, label masking, NF4 quantization, and LoRA math |
| [**Complete Parameter & Config Reference**](docs/parameters_reference.md) | Detailed breakdown of every YAML, CLI, training, inference, server, schema, and evaluation parameter + tuning playbooks |

---

## 🏗️ Architecture Overview

```mermaid
flowchart TD
    subgraph DataEngine ["Data Engine & Generator"]
        A["Production-Diverse Templates (8 Types incl. info & FX) + Optional Real Logs"] --> B["IndianSMSGenerator + Real Log Validation & Cross-Split Dedup"]
        B --> C["Template-Disjoint JSONL Splits (train.jsonl / val.jsonl / test.jsonl)"]
    end

    subgraph TrainingPipeline ["Fine-Tuning Pipeline (PEFT + TRL)"]
        D["Base Model: Qwen/Qwen3.5-4B (4-bit NF4 / BF16 / FP16)"] --> E["LoRA Adapter (all-linear: GQA + GatedDeltaNet + MLP)"]
        C --> F["TRL SFTTrainer (completion_only_loss=true, max_length=512)"]
        E --> F
        F --> G["Versioned Adapter Runs (output/qwen-sms-qlora/runs/<timestamp> & latest)"]
    end

    subgraph ProductionServing ["Production Inference & API"]
        G --> H["SMSExtractorEngine (Micro-Batched Inference + OOM Backoff + Regex Fallback)"]
        D --> H
        H --> I["FastAPI + ThreadPoolExecutor + Gunicorn/Uvicorn"]
        H --> J["Merged Standalone Model (safetensors for vLLM / Ollama)"]
        I --> K["Validated SMSEntity JSON + X-Request-ID + OTel Spans/Metrics"]
    end
```

---

## ✨ Key Features

- **Fast Package Management with `uv`**: Deterministic environment and lockfile (`pyproject.toml` + `uv.lock`) targeting Python `3.12` (`>=3.12, <3.13`).
- **Qwen3.5 Fine-Tuning via PEFT + TRL**:
  - Default `Qwen/Qwen3.5-4B` in `qlora` mode (`4-bit NF4`, double quantization) with `target_modules: "all-linear"` adapting all `12` linear projection types across Qwen3.5's `24` GatedDeltaNet linear-attention layers, `8` GQA full-attention layers, and `32` SwiGLU MLP blocks (plus `Qwen/Qwen3.5-2B`, `0.8B`, `9B`, and `Qwen2.5` alternatives).
  - Uses **`completion_only_loss: true`** (`enable_thinking=False` chat prompts paired with compact assistant JSON completions) so loss is computed strictly on extracted JSON tokens rather than prompt SMS tokens.
  - Supports **versioned runs** (`output/qwen-sms-qlora/runs/<timestamp>/`, atomic `latest` symlink, `run_metadata.json`), warm-starting (`--init-adapter`), exact checkpoint resume (`--resume-from-checkpoint`), `load_best_model_at_end: true`, and **portable relative path sanitization** (no host user paths written inside outputs).
- **Production-Diverse SMS Corpus & Real-Log Blending**:
  - Covers all **8 schema types** (`debit`, `credit`, `otp`, `bill`, `refund`, `promo`, `info`, `spam`), `10` banks, `33` commercial merchants, `6` P2P contacts, `4` wallets, `7` UPI apps, Indian lakh/crore number formatting, terse `Rs.500/-` formats, failed/declined transactions & AutoPay pre-debit notices (`info`), and international card spends (`USD`, `EUR`, `GBP`, `AED`, `SGD`).
  - **Template-disjoint splits** (`holdout_eval_templates: true`) reserve unseen phrasing templates for `val`/`test` and enforce zero cross-split duplicates.
  - **Real SMS log ingestion** (`load_real_sms_records`, `blend_real_and_synthetic_splits`) validates external `.jsonl`, `.json`, or `.csv` annotations against `SMSEntity` and deduplicates before blending.
- **Resilient, Memory-Safe Inference Engine (`SMSExtractorEngine`)**:
  - Sets `enable_thinking=False` cleanly in chat prompts to prevent `<think>` blocks from truncating JSON outputs.
  - Micro-batched `extract_batch()` (auto defaults to **`2` on MPS**, **`8` on CUDA/CPU**) with `torch.inference_mode()`, explicit cache clearing, optional `use_4bit` loading, and **automatic sequential `batch_size=1` OOM backoff**.
  - Revision pinning (`SLM_MODEL_REVISION`) and deterministic regex fallback for failed/declined SMS, KYC/parcel/utility phishing, multi-currency amounts, accounts, OTPs, and reference IDs.
- **Production FastAPI Microservice & OpenTelemetry**:
  - Lifespan-managed engine initialization, non-blocking `ThreadPoolExecutor` offload with W3C OTel context propagation (`X-Trace-ID`), `X-Request-ID` correlation, strict `1–480` char validation, split Kubernetes probes (`/health/live` vs `/health/ready`), graceful shutdown draining, PII-safe OTel spans/metrics, and `gunicorn.conf.py`.

---

## 📂 Project Directory Structure

```text
slm-sms-extractor/
├── pyproject.toml                        # UV project definition, scripts, Ruff, Pytest & Coverage config
├── uv.lock                               # Locked dependency graph
├── Makefile                              # Dev, data, train, evaluate, serve, notebook-run, & test targets
├── gunicorn.conf.py                      # Production Gunicorn + UvicornWorker configuration
├── .env.example                          # Documented environment variable template
├── .gitignore                            # Ignores .venv, .env, output/, models/, .coverage, htmlcov/
├── README.md                             # Project overview & quickstart
├── docs/                                 # Deep-dive learning & engineering guides
│   ├── README.md                         # Documentation hub & recommended reading path
│   ├── solution_architecture.md          # End-to-end architecture, sequence flows, artifacts & memory lifecycle
│   ├── design_decisions.md               # Engineering rationale & lessons learned
│   ├── llm_architecture_guide.md         # Transformers, Qwen3.5 hybrid GatedDeltaNet + GQA, NF4 & LoRA guide
│   └── parameters_reference.md           # Full YAML, CLI, training, inference, schema & metrics reference
├── config/
│   ├── generation_config.yaml            # Corpus size, splits, holdout templates, & class ratios
│   └── train_config.yaml                 # Base model, QLoRA, LoRA, & SFTTrainer hyperparameters
├── src/
│   └── slm_sms/
│       ├── __init__.py
│       ├── py.typed                      # PEP 561 typed package marker
│       ├── cli.py                        # Typer CLI (`slm-sms` and subcommands)
│       ├── core/                         # Infrastructure
│       │   ├── __init__.py
│       │   ├── config.py                 # Settings singleton, YAML loader, & relative-path utilities
│       │   ├── logging.py                # Centralized JSON/text logging with OTel trace correlation
│       │   └── telemetry.py              # OpenTelemetry tracing, metrics, OTLP export, & FastAPI setup
│       ├── data/
│       │   ├── __init__.py
│       │   ├── schema.py                 # Pydantic SMSEntity, TransactionType, & SMSChatSample models
│       │   ├── generator.py              # Thread-safe production-diverse Indian SMS generator
│       │   └── dataset.py                # JSONL/JSON/CSV ingestion, dedup, blending, & HF DatasetDict
│       ├── models/
│       │   ├── __init__.py
│       │   └── model_loader.py           # Device detection, QLoRA setup, adapter resolution & cache cleanup
│       ├── training/
│       │   ├── __init__.py
│       │   ├── trainer.py                # TRL SFTTrainer pipeline, completion-only loss & run versioning
│       │   └── metrics.py                # ExtractionMetricsReport (JSON validity, per-field & per-type scores)
│       └── inference/
│           ├── __init__.py
│           ├── engine.py                 # SMSExtractorEngine (micro-batched generation, OOM backoff, fallback)
│           └── server.py                 # FastAPI microservice with probes, validation, & request IDs
├── scripts/
│   ├── generate_data.py                  # Standalone data generation & real-SMS blending script
│   ├── train.py                          # Standalone fine-tuning script
│   ├── evaluate.py                       # Standalone batched test-set evaluation script
│   ├── inference.py                      # Single SMS CLI inference script
│   ├── serve.py                          # Uvicorn server runner (loads .env)
│   └── export_merged_model.py            # Merges LoRA weights into base model for vLLM / Ollama
├── tests/
│   ├── conftest.py                       # Shared offline-safe pytest fixtures
│   ├── unit/
│   │   ├── test_config.py                # Settings, YAML configs, & relative-path sanitization tests
│   │   ├── test_schema.py                # Schema validators & JSON parsing tests
│   │   ├── test_generator.py             # Generator splits, label consistency, dedup & real-log blend tests
│   │   ├── test_inference.py             # Prompts, batching, OOM backoff, regex fallback & metrics tests
│   │   ├── test_telemetry.py             # OpenTelemetry trace, metric, PII, & log-correlation tests
│   │   └── test_trainer.py               # QLoRA, Qwen3.5 hybrid LoRA, completion masking, & metadata tests
│   ├── integration/
│   │   └── test_server_integration.py    # End-to-end FastAPI validation, probes, & request-ID tests
│   └── load/
│       └── locustfile.py                 # Locust load testing suite
├── notebooks/
│   └── qwen_sms_fine_tuning.ipynb        # Interactive end-to-end notebook (Sections 1–10 incl. cleanup)
└── data/                                 # Generated production-diverse JSONL splits (1600 / 200 / 200 samples)
    ├── train.jsonl
    ├── val.jsonl
    └── test.jsonl
```

---

## ⚡ Quickstart with UV

### 1. Install `uv`
```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Sync Dependencies
```bash
cd slm-sms-extractor

# Core dependencies only
uv sync

# Core + Jupyter Notebook + Dev/Test/Load tools
uv sync --extra notebook --extra dev

# Optional: include CUDA bitsandbytes extra on Linux NVIDIA GPUs
uv sync --extra cuda --extra dev
```

### 3. Verify Hardware & Environment
```bash
make check-hw
# Or directly:
uv run python -c "
import torch, transformers, peft, trl
print('PyTorch Version:     ', torch.__version__)
print('Transformers Version:', transformers.__version__)
print('CUDA Available:      ', torch.cuda.is_available())
print('MPS (Apple Silicon): ', torch.backends.mps.is_available())
"
```

---

## ⚙️ Configuration & Environment Variables

Configuration is centralized in [`src/slm_sms/core/config.py`](src/slm_sms/core/config.py) via the `settings` singleton and automatically loads `.env` if present. Pipeline YAML configs live in [`config/`](config/) (`generation_config.yaml`, `train_config.yaml`). For full documentation of every config field, see [`docs/parameters_reference.md`](docs/parameters_reference.md).

Copy the template to get started locally:
```bash
cp .env.example .env
```

| Variable | Default (`Settings`) | Description |
|----------|----------------------|-------------|
| `SLM_MODEL_ID` | `Qwen/Qwen3.5-4B` | Hugging Face model ID or local model directory |
| `SLM_MODEL_REVISION` | *unset* | Git commit hash to pin model & tokenizer downloads |
| `SLM_ADAPTER_PATH` | *unset* | Path to fine-tuned LoRA adapter directory (auto-resolves `latest`) |
| `SLM_TUNING_MODE` | `lora` (`.env.example`: `qlora`) | Fine-tuning adaptation mode when not set via YAML/CLI: `lora` or `qlora` |
| `SLM_QLORA_BITS` | `4` | Quantization bit width (`4` or `8`) when `qlora` is active |
| `SLM_QLORA_QUANT_TYPE` | `nf4` | 4-bit quantization type: `nf4` or `fp4` |
| `SLM_QLORA_DOUBLE_QUANT` | `true` | Enable nested double quantization (`true`/`false`) |
| `SLM_QLORA_COMPUTE_DTYPE` | `auto` | QLoRA compute dtype: `auto`, `bfloat16`, `float16`, or `float32` |
| `SLM_USE_4BIT` / `SLM_USE_8BIT` | `false` | Legacy boolean aliases to select 4-bit or 8-bit QLoRA |
| `HF_HOME` | `~/.cache/huggingface` | Persistent directory for cached model weights |
| `SLM_MAX_NEW_TOKENS` | `128` | Max generated tokens per SMS |
| `SLM_TEMPERATURE` | `0.01` | Sampling temperature (`0` for greedy decoding) |
| `SLM_TOP_P` | `0.95` | Nucleus sampling probability |
| `SLM_LAZY_LOAD` | `false` | If `true`, starts API without loading weights (`503` on `/health/ready`) |
| `SLM_CORS_ORIGINS` | `http://localhost:3000` | Comma-separated allowed CORS origins |
| `SLM_API_KEY` | *unset* (`.env.example`: `changeme`) | Configured in `Settings` (auth middleware is not enforced yet) |
| `SLM_INFERENCE_THREADS` | `2` (`.env.example`: `1`) | `ThreadPoolExecutor` worker count for async inference offload |
| `SLM_DRAIN_SECONDS` | `10` | Seconds to drain in-flight requests during lifespan shutdown |
| `SLM_LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `SLM_LOG_JSON` | *auto* | Force JSON (`true`) or plain text (`false`); auto-detects non-TTY |
| `SLM_ENVIRONMENT` | `development` | OpenTelemetry `deployment.environment.name` resource attribute |
| `SLM_OTEL_ENABLED` | `true` | Enable OpenTelemetry instrumentation (`true`/`false`) |
| `OTEL_SERVICE_NAME` | `slm-sms` | OpenTelemetry `service.name` resource attribute |
| `SLM_OTEL_EXPORTER` | *auto* (`otlp` / `none`) | Exporter backend: `otlp`, `console`, or `none` |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | *unset* | Collector base URL (e.g., `http://localhost:4318` or `http://localhost:4317`) |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `http/protobuf` | OTLP transport protocol: `http/protobuf` or `grpc` |
| `SLM_OTEL_TRACE_SAMPLE_RATE` | `1.0` | Head-based trace sampling ratio (`0.0`–`1.0`) |
| `SLM_OTEL_METRIC_EXPORT_INTERVAL_MS` | `15000` | Periodic metric reader export interval in milliseconds |
| `SLM_OTEL_EXCLUDED_URLS` | `/health,/health/live,/health/ready` | Comma-separated URL patterns excluded from HTTP server spans |
| `GUNICORN_WORKERS` | `1` | Gunicorn worker processes (keep at `1` per GPU) |
| `GUNICORN_PORT` | `8000` | Gunicorn bind port |
| `GUNICORN_TIMEOUT` | `120` | Gunicorn worker timeout in seconds |

---

## 📊 Indian SMS Corpus Generator & Real Logs

The repository ships with **`2,000` production-diverse samples** in `data/` (**`1,600` train / `200` val / `200` test**, `80/10/10` split) using Hugging Face chat-template format validated against [`SMSEntity`](src/slm_sms/data/schema.py):

```json
{
  "messages": [
    {
      "role": "system",
      "content": "Extract structured JSON from SMS. Output valid JSON only."
    },
    {
      "role": "user",
      "content": "[VM-HDFCBK] Rs.1,450.00 debited from A/c **4821 on 23-11-26 to swiggy@axisbank (UPI Ref: 432819284129). Avl Bal: Rs.34,210.50."
    },
    {
      "role": "assistant",
      "content": "{\"type\":\"debit\",\"amount\":1450.0,\"currency\":\"INR\",\"merchant\":\"swiggy@axisbank\",\"account\":\"4821\",\"balance\":34210.5,\"reference_id\":\"432819284129\",\"date_time\":\"23-11-26\",\"category\":\"food_dining\",\"spam\":false}"
    }
  ]
}
```

**Extracted `SMSEntity` fields**: `type` (`debit`, `credit`, `otp`, `bill`, `refund`, `promo`, `info`, `spam`), `amount`, `currency`, `merchant`, `account`, `balance`, `reference_id`, `date_time`, `otp`, `category`, and `spam`.

### Generate Synthetic Splits & Blend Real Production SMS
You can use synthetic generation alone (with unseen phrasing templates held out for `val`/`test`) or blend your own anonymized real SMS annotations (`.jsonl`, `.json`, or `.csv`):

```bash
# Default via config/generation_config.yaml (2000 samples, 80/10/10, template holdout)
make generate-data-config

# Blend real labeled production SMS logs with synthetic diversity (deduplicated across splits)
make generate-data-config REAL_DATA=path/to/real_labeled_sms.jsonl

# Via unified Typer CLI (add --no-holdout-templates to mix all phrasings into train)
uv run slm-sms generate --config config/generation_config.yaml
uv run slm-sms generate --samples 2000 --real-data path/to/real_sms.csv --output-dir ./data --seed 42

# Or via standalone script
uv run python scripts/generate_data.py --config config/generation_config.yaml --real_data_path path/to/real_sms.jsonl
```

---

## 🧠 Model Fine-Tuning Pipeline

Fine-tuning uses **PEFT LoRA** and **TRL `SFTTrainer`** (`src/slm_sms/training/trainer.py`). Precision flags (`bf16`, `fp16`, `use_cpu`), gradient checkpointing, completion-only loss masking, and device cache cleanup are configured automatically.

### Hardware & Adaptation Modes (LoRA vs QLoRA)
- **Quantized LoRA (`tuning_mode: "qlora"`, default for `Qwen/Qwen3.5-4B`)**: Loads frozen base weights in **4-bit NF4/FP4** (or **8-bit**) via `bitsandbytes` on **CUDA or Apple Silicon MPS** (fails fast with install guidance if `bitsandbytes` or device support is missing).
- **Standard LoRA (`tuning_mode: "lora"`)**: Trains LoRA adapters over unquantized base weights (`bfloat16`/`float16` on CUDA, `float16` on MPS, `float32` on CPU).
  - Switch via `config/train_config.yaml`, `.env` (`SLM_TUNING_MODE=lora`), CLI (`--mode lora`), `Makefile` (`TUNING_MODE=lora`), or Section 5 of the notebook (`TUNING_MODE = "lora"`).

### Default Production Training Settings (`config/train_config.yaml`)
- **Base model & LoRA**: `Qwen/Qwen3.5-4B`, `r: 16`, `lora_alpha: 32`, `lora_dropout: 0.05`, `target_modules: "all-linear"` (adapting all `12` linear projection types across attention, GatedDeltaNet, and MLP blocks).
- **Completion-Only Loss**: `completion_only_loss: true` renders prompts with `enable_thinking=False` and `add_generation_prompt=True` so prompt tokens are masked (`-100`) and loss is calculated solely on assistant JSON + `<|im_end|>`.
- **Sequence Length & Schedule**: `max_length: 512` (prevents truncation on long multi-line production SMS), `num_train_epochs: 2`, `gradient_accumulation_steps: 16` (`200` optimizer steps on `1,600` samples), `eval_steps: 50`, `load_best_model_at_end: true`.

### Run Training
```bash
# Default Qwen3.5-4B 4-bit QLoRA via config/train_config.yaml
uv run slm-sms train --config config/train_config.yaml --description "Production-diverse 4-bit QLoRA run"

# Override model ID / hyperparams directly on CLI
uv run slm-sms train \
  --model-id "Qwen/Qwen3.5-4B" \
  --mode qlora \
  --data-dir ./data \
  --output-dir ./output/qwen-sms-qlora \
  --epochs 2 \
  --batch-size 1 \
  --grad-accum 16 \
  --max-length 512 \
  --learning-rate 2e-4

# Switch between QLoRA and unquantized LoRA via --mode
uv run slm-sms train --config config/train_config.yaml --mode lora
uv run slm-sms train --config config/train_config.yaml --mode qlora

# Or via Makefile
make train RUN_DESC="Qwen3.5-4B 4-bit QLoRA"
make train MODEL_ID=Qwen/Qwen3.5-2B TUNING_MODE=lora RUN_DESC="Qwen3.5-2B LoRA"

# Or via standalone script
uv run python scripts/train.py --config config/train_config.yaml --description "Production SMS QLoRA"

# List all saved versions, descriptions, losses, and git commits
uv run slm-sms runs   # or: make list-runs

# Warm-start a new versioned run from a previously trained LoRA adapter (fresh optimizer)
uv run slm-sms train --config config/train_config.yaml \
  --init-adapter ./output/qwen-sms-qlora/latest \
  --description "Continue fine-tuning on real production logs"

# Or resume exact mid-run optimizer + scheduler + step state from a checkpoint-* directory
uv run slm-sms train --config config/train_config.yaml \
  --resume-from-checkpoint ./output/qwen-sms-qlora/runs/<timestamp>/checkpoint-100 \
  --epochs 3
```

Each training run creates an immutable directory at `output/qwen-sms-qlora/runs/<timestamp>/` (including `run_metadata.json` and portable workspace-relative paths) and updates the relative symlink `output/qwen-sms-qlora/latest` upon completion. `SMSExtractorEngine` and `scripts/export_merged_model.py` automatically resolve `./output/qwen-sms-qlora` to `latest` (or you can pin a specific run timestamp). Pass `--no-versioned` to write directly to `--output-dir`.

---

## 📈 Evaluation & Benchmarking

Evaluate predictions against `./data/test.jsonl` using [`src/slm_sms/training/metrics.py`](src/slm_sms/training/metrics.py) with memory-safe batched inference:

```bash
# Via CLI (defaults: max-samples=100, auto batch-size 2 on MPS / 8 on CUDA & CPU)
uv run slm-sms evaluate --test-file ./data/test.jsonl --adapter-path ./output/qwen-sms-qlora --max-samples 100

# Or via Makefile / standalone script
make evaluate ADAPTER_PATH=output/qwen-sms-qlora/latest
uv run python scripts/evaluate.py --test_file ./data/test.jsonl --adapter_path ./output/qwen-sms-qlora --max_samples 100
```

`ExtractionMetricsReport` computes and reports:
- `total_samples`, `valid_json_count`, `json_validity_rate`
- `type_accuracy`, `amount_accuracy`, `merchant_accuracy`, `account_accuracy`
- `reference_id_accuracy`, `date_time_accuracy`, `otp_accuracy`, `currency_accuracy`
- `spam_precision`, `spam_recall`, `spam_f1`
- `overall_score` (`0.25*json + 0.25*type + 0.20*amount + 0.15*merchant + 0.15*account`) and `per_type_accuracy` breakdown

---

## 📓 Interactive Jupyter Notebook

Launch the end-to-end notebook ([`notebooks/qwen_sms_fine_tuning.ipynb`](notebooks/qwen_sms_fine_tuning.ipynb)) covering setup, production data generation, zero-shot baseline, LoRA config, QLoRA fine-tuning, test benchmarking, interactive single/batched inference, FastAPI + OTel trace verification, export commands, and Section 10 kernel resource cleanup:

```bash
uv run --extra notebook --extra dev jupyter lab notebooks/qwen_sms_fine_tuning.ipynb
# Or via Makefile:
make notebook-run
```

---

## 🔍 Single SMS CLI Inference

Test extraction directly from the terminal (falls back to regex parsing automatically if weights cannot be loaded offline):

```bash
# Via CLI
uv run slm-sms infer "[VM-HDFCBK] Rs.1,450.00 debited from A/c **4821 on 23-11-26 to swiggy@axisbank (UPI Ref: 432819284129). Avl Bal: Rs.34,210.50."

# Or via Makefile / standalone script
make infer ADAPTER_PATH=output/qwen-sms-qlora/latest
uv run python scripts/inference.py --text "489201 is your secret OTP for transaction of Rs.2,499.00 on your Axis Bank Card **7712 at ZOMATO."
```

---

## 🚀 Production Serving with FastAPI & Gunicorn

### Start the Server

**Production (Gunicorn + `UvicornWorker`):**
```bash
SLM_MODEL_ID="Qwen/Qwen3.5-4B" \
SLM_ADAPTER_PATH="./output/qwen-sms-qlora" \
uv run gunicorn slm_sms.inference.server:app -c gunicorn.conf.py
# Or: make serve-prod
```

**Development / CLI:**
```bash
# Via unified CLI
uv run slm-sms serve --port 8000 --model-id "Qwen/Qwen3.5-4B" --adapter-path ./output/qwen-sms-qlora

# Or via script with auto-reload & .env loading
uv run python scripts/serve.py --reload
```

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Service metadata & `engine_loaded` status |
| `GET` | `/health/live` | Liveness probe — always returns `200` (`{"status": "alive"}`) |
| `GET` | `/health/ready` | Readiness probe — returns `200` with device once loaded, `503` otherwise |
| `GET` | `/health` | Legacy liveness alias (`{"status": "healthy"}`) |
| `POST` | `/api/v1/extract` | Single SMS extraction (`text`: 1–480 chars) |
| `POST` | `/api/v1/extract/batch` | Micro-batched extraction (`texts`: 1–50 strings, each 1–480 chars) |
| `GET` | `/docs` | Interactive OpenAPI / Swagger UI |

All responses include `X-Request-ID` (echoes incoming `X-Request-ID` or generates a UUID4) and `X-Trace-ID` (active W3C OpenTelemetry trace ID when tracing is enabled).

---

## 📡 Observability (OpenTelemetry)

Observability is implemented in [`src/slm_sms/core/telemetry.py`](src/slm_sms/core/telemetry.py) across all three pillars:

1. **Distributed Tracing**:
   - FastAPI HTTP instrumentation (`FastAPIInstrumentor`) honors incoming W3C `traceparent` / `tracestate` headers, excludes `/health*` probe polling and ASGI micro-spans, and injects `http.request_id`.
   - `run_in_executor_with_context()` propagates OTel context across `ThreadPoolExecutor` boundaries into `SMSExtractorEngine` child spans (`slm.engine.extract`, `slm.llm.generate`, `slm.entity.parse`, `slm.fallback.regex`, `slm.engine.extract_batch`, `slm.llm.generate_batch`).
   - Training runs emit `slm.training.run`, `slm.training.init_model`, `slm.training.sft`, and `slm.training.eval` spans.
   - **PII Safe**: Raw SMS bodies and extracted OTPs/account numbers are never attached to spans or metrics.
2. **Metrics** (exported via OTLP with custom latency buckets):
   - `slm.inference.requests` (`Counter`: `operation`, `mode`, `status`, `entity_type`)
   - `slm.inference.duration` (`Histogram`, ms)
   - `slm.inference.batch_size` (`Histogram`)
   - `slm.inference.tokens.input` / `slm.inference.tokens.output` (`Counter`)
   - `slm.inference.fallback.total` (`Counter`: `reason`)
   - `slm.engine.ready` (`UpDownCounter`: `1` ready / `0` unloaded)
3. **Correlated JSON Logs**:
   - Every log line from `_JsonFormatter` automatically includes `trace_id`, `span_id`, and `trace_flags` when emitted inside an active span.

### Quick Local Collector Example (Jaeger / OTLP)
```bash
# Run Jaeger all-in-one with OTLP enabled (UI at http://localhost:16686)
docker run --rm -p 16686:16686 -p 4317:4317 -p 4318:4318 jaegertracing/all-in-one:latest

# Start the API exporting traces & metrics over OTLP HTTP
make serve-otel   # or set OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

For quick local debugging without a collector, run `make serve-console-otel` (`SLM_OTEL_EXPORTER=console`).

### Example Requests

**Single Extraction:**
```bash
curl -X POST "http://localhost:8000/api/v1/extract" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "[VM-HDFCBK] Rs.1,450.00 debited from A/c **4821 on 23-11-26 to swiggy@axisbank (UPI Ref: 432819284129). Avl Bal: Rs.34,210.50."
  }'
```

**Response:**
```json
{
  "success": true,
  "entity": {
    "type": "debit",
    "amount": 1450.0,
    "currency": "INR",
    "merchant": "swiggy@axisbank",
    "account": "4821",
    "balance": 34210.5,
    "reference_id": "432819284129",
    "date_time": "23-11-26",
    "category": "food_dining",
    "spam": false
  },
  "latency_ms": 32.4,
  "fallback_used": false
}
```

**Batch Extraction (1–50 items):**
```bash
curl -X POST "http://localhost:8000/api/v1/extract/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "[VM-HDFCBK] Rs.1,450.00 debited from A/c **4821 to swiggy@axisbank",
      "489201 is your secret OTP for transaction of Rs.2,499.00 on your Axis Bank Card **7712 at ZOMATO."
    ]
  }'
```

---

## 📦 LoRA Weight Merging & Export

Merge a trained LoRA adapter back into the base weights for standalone deployment with **vLLM**, **Triton**, or **Ollama**:

```bash
make export-model
# Or directly:
uv run python scripts/export_merged_model.py \
  --base_model "Qwen/Qwen3.5-4B" \
  --adapter_path ./output/qwen-sms-qlora \
  --output_dir ./models/qwen-sms-merged
```

---

## 🧪 Testing, Coverage, Linting & Load Testing

### Unit & HTTP Integration Tests (with Coverage)
`pytest` is configured in [`pyproject.toml`](pyproject.toml) to measure coverage on `src/slm_sms` (`--cov-fail-under=60`) and write an HTML report to `htmlcov/index.html`:

```bash
# Run unit & FastAPI integration tests (tests/load/ is automatically excluded)
make test          # or: uv run --extra dev pytest -v
make test-unit
make test-integration
make lint
make format
make generate-data-config
make train
make evaluate ADAPTER_PATH=output/qwen-sms-qlora/latest
```

### Linting & Formatting (Ruff)
```bash
uv run --extra dev ruff check src/ scripts/ tests/
uv run --extra dev ruff format --check src/ scripts/ tests/
```

### Load Testing (Locust)
[`tests/load/locustfile.py`](tests/load/locustfile.py) simulates mixed production traffic (`70%` single extract, `20%` batch extract of 2–10 SMS, `10%` health probes):

```bash
# Terminal 1: start the API server (use SLM_LAZY_LOAD=true only for fallback/validation benchmarks)
uv run python scripts/serve.py --port 8000

# Terminal 2: launch Locust UI at http://localhost:8089
make load-test
# Or run 60s headless load test (50 users):
make load-test-headless
```
