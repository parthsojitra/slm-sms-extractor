# Solution Architecture

**SLM-SMS** separates offline **Data Preparation & Fine-Tuning** from online **Inference & Observability** while sharing a single canonical Pydantic contract ([`SMSEntity`](../src/slm_sms/data/schema.py)) across both planes.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    subgraph Offline ["Offline Data & Training Plane"]
        CFG["YAML Configs (generation_config.yaml & train_config.yaml)"] --> GEN["IndianSMSGenerator + Real Log Ingestion"]
        REAL["Optional Real SMS Logs (.jsonl / .json / .csv)"] --> GEN
        GEN --> SPLITS["Deduplicated Splits (data/train.jsonl, val.jsonl, test.jsonl)"]
        SPLITS --> PIPE["SMSTrainingPipeline (PEFT + TRL SFTTrainer)"]
        BASE["Base Weights: Qwen/Qwen3.5-4B (4-bit NF4 / FP16 / BF16)"] --> PIPE
        PIPE --> ART["Versioned Adapters (output/qwen-sms-qlora/runs/<run_id> & latest)"]
    end

    subgraph Online ["Online Inference & Serving Plane"]
        ART --> ENG["SMSExtractorEngine (Micro-Batched Model + Regex Fallback)"]
        BASE --> ENG
        API["FastAPI Microservice + ThreadPoolExecutor + Gunicorn"] --> ENG
        CLIENT["API Clients / Locust"] --> API
        API --> JSON["Validated SMSEntity JSON + X-Request-ID + X-Trace-ID"]
        API --> OTEL["OpenTelemetry Collector (OTLP Traces & Metrics) + JSON Logs"]
    end

    ART -. "Export merged weights" .-> MERGED["Merged Standalone Model (models/qwen-sms-merged for vLLM / Ollama)"]
```

---

## 2. Offline Data & Feature Engineering Plane

Implemented across [`schema.py`](../src/slm_sms/data/schema.py), [`generator.py`](../src/slm_sms/data/generator.py), and [`dataset.py`](../src/slm_sms/data/dataset.py):

1. **Canonical Extraction Contract ([`SMSEntity`](../src/slm_sms/data/schema.py)):**
   - Enforces `type` (`debit`, `credit`, `otp`, `bill`, `refund`, `promo`, `info`, `spam`), `amount`, `currency`, `merchant`, `account`, `balance`, `reference_id`, `date_time`, `otp`, `category`, and `spam`.
   - `to_compact_json()` omits `None` fields (`exclude_none=True`) so training completions stay minimal (`~35–80` tokens) and unambiguous.
   - Pre-validators (`clean_type`, `clean_currency`, `clean_account`, `clean_amount`) normalize currency markers (`Rs.`, `₹`, `INR`, `USD`, etc.), masked card/account strings (`**4821`, `Card 4821 (Axis)`), and `/-` suffixes.
2. **Production-Diverse Synthesizer ([`IndianSMSGenerator`](../src/slm_sms/data/generator.py)):**
   - Driven by [`config/generation_config.yaml`](../config/generation_config.yaml) with isolated `random.Random(seed)` RNG state.
   - Generates multi-format banking SMS (DLT headers with `-S`/`-T` suffixes, multi-line alerts, P2P VPAs/names, wallets, ATM/POS/ECom/NEFT/IMPS/NACH/EMI, international FX charges, failed/declined alerts, AutoPay pre-debit mandates, phishing vs promos).
   - Every generated label matches observable fields in the SMS text.
   - Supports **template-disjoint holdout splits (`holdout_eval_templates=True`)**: training sees the training template pool while `validation` and `test` sample unseen phrasing templates.
3. **Real SMS Log Ingestion & Leakage-Free Blending ([`dataset.py`](../src/slm_sms/data/dataset.py)):**
   - `load_real_sms_records()` accepts `.jsonl`, `.json`, or `.csv` annotations in chat, nested (`sms_text` + `entity`), or flat CSV column formats and validates every row through `SMSEntity`.
   - `normalize_sms_for_dedup()` + `deduplicate_chat_records()` prevent identical normalized messages from leaking across `train`, `validation`, and `test`.

---

## 3. Fine-Tuning, Versioning & Artifact Plane

Implemented in [`model_loader.py`](../src/slm_sms/models/model_loader.py) and [`trainer.py`](../src/slm_sms/training/trainer.py):

```mermaid
flowchart TD
    START["SMSTrainingPipeline.train()"] --> RESUME["_resolve_resume_checkpoint() (if checkpoint supplied)"]
    RESUME --> INIT["initialize_model_and_tokenizer() (4-bit/8-bit QLoRA or LoRA + all-linear PEFT)"]
    INIT --> COMP["_to_completion_only_dataset() (prompt via enable_thinking=False + assistant JSON)"]
    COMP --> SFT["SFTTrainer.train() (completion_only_loss=True, max_length=512)"]
    SFT --> SAVE["Save LoRA Adapter + Tokenizer + Trainer State"]
    SAVE --> EVAL["Final Validation Evaluation (eval_loss & token accuracy)"]
    EVAL --> CLEAN["del trainer + clear_device_cache() (free AdamW optimizer states)"]
    CLEAN --> META["Write run_metadata.json + sanitize_run_output_paths()"]
    META --> SYMLINK["Atomic .latest.tmp.<pid> -> latest symlink swap"]
```

### Artifact Directory Layout
Every versioned training run creates an immutable folder without overwriting previous experiments:

```text
output/qwen-sms-qlora/
├── latest -> runs/<timestamp>            # Atomically updated only after full train+eval success
└── runs/
    └── 20261205_121713/
        ├── adapter_config.json           # PEFT rank, alpha, dropout, and 12 adapted module names
        ├── adapter_model.safetensors     # Trained LoRA weights (~32.46M params for Qwen3.5-4B r=16)
        ├── tokenizer.json / tokenizer_config.json / chat_template.jinja
        ├── checkpoint-150/               # Intermediate Trainer checkpoints (bounded by save_total_limit)
        ├── checkpoint-200/
        ├── run_metadata.json             # Git commit/branch, lineage, LoRA/QLoRA config, dataset & metrics
        ├── train_results.json / eval_results.json / trainer_state.json
        └── README.md                     # Auto-generated PEFT model card
```

### Path Portability
[`to_relative_path()`](../src/slm_sms/core/config.py) and [`sanitize_run_output_paths()`](../src/slm_sms/training/trainer.py) strip local workspace prefixes before saving `run_metadata.json`, `trainer_state.json`, checkpoint states, and CLI/notebook logs so artifacts contain portable relative paths (`output/qwen-sms-qlora/runs/...`) rather than developer home directories.

---

## 4. Production Serving & Inference Lifecycle

Implemented in [`engine.py`](../src/slm_sms/inference/engine.py) and [`server.py`](../src/slm_sms/inference/server.py):

```mermaid
sequenceDiagram
    participant C as Client
    participant MW as Request-ID & OTel Middleware
    participant API as FastAPI Async Route
    participant TP as ThreadPoolExecutor
    participant ENG as SMSExtractorEngine
    participant LLM as Qwen3.5 Model / Regex Fallback

    C->>MW: POST /api/v1/extract (optional X-Request-ID, traceparent)
    MW->>API: Attach request_id + active OTel span context
    API->>TP: run_in_executor_with_context(engine.extract, text)
    TP->>ENG: Acquire engine on active context
    ENG->>LLM: Render chat prompt (enable_thinking=False) + inference_mode generate()
    alt Valid JSON matching SMSEntity
        LLM-->>ENG: Compact JSON string -> validated SMSEntity
        ENG-->>TP: entity + latency_ms + fallback_used=false
    else Offline or JSON/schema parse error
        ENG->>LLM: _fallback_regex_extraction(text)
        LLM-->>ENG: Deterministic SMSEntity
        ENG-->>TP: entity + latency_ms + fallback_used=true
    end
    TP-->>API: Result dict + propagated child OTel spans
    API-->>C: JSON Response + X-Request-ID + X-Trace-ID headers
```

### Key Production Serving Behaviors
- **Lifespan Management:** [`create_app()`](../src/slm_sms/inference/server.py) loads `SMSExtractorEngine` once during ASGI startup (`app.state.engine`), eliminating per-request cold-start races. Setting `SLM_LAZY_LOAD=true` starts HTTP endpoints cleanly while `/health/ready` returns `503` until an engine is present.
- **Non-Blocking Event Loop:** Synchronous PyTorch/CUDA/MPS inference runs inside a dedicated `ThreadPoolExecutor` (`SLM_INFERENCE_THREADS`) wrapped by `run_in_executor_with_context()` so ASGI health probes stay responsive and OpenTelemetry spans keep parent-child linkage across threads.
- **Graceful Shutdown:** On `SIGTERM`, the lifespan hook waits `SLM_DRAIN_SECONDS` (paired with `graceful_timeout = SLM_DRAIN_SECONDS + 5` in [`gunicorn.conf.py`](../gunicorn.conf.py)), marks `slm.engine.ready` to `0`, flushes OTel spans/metrics, shuts down the executor, and releases the engine.
- **Adaptive Memory Management:** `extract_batch(texts, batch_size=None)` chunks prompts cleanly (`2` on MPS, `8` on CUDA/CPU by default), executes under `torch.inference_mode()`, frees `inputs`/`outputs` tensors between chunks, clears MPS/CUDA allocator caches, and automatically falls back to `batch_size=1` if a chunk triggers an out-of-memory error.

---

## 5. Observability Architecture (OpenTelemetry + JSON Logs)

Implemented across [`telemetry.py`](../src/slm_sms/core/telemetry.py) and [`logging.py`](../src/slm_sms/core/logging.py):

- **Traces:** Distributed spans connect HTTP handling (`POST /api/v1/extract`), inference orchestration (`slm.engine.extract` / `slm.engine.extract_batch`), generation (`slm.llm.generate` / `slm.llm.generate_batch`), schema parsing (`slm.entity.parse`), and fallback recovery (`slm.fallback.regex`). `/health*` probe URLs are excluded by default to keep trace storage clean.
- **Metrics:** Custom histograms and counters export request throughput, duration distribution, batch size, input/output token usage, fallback reason counts, and readiness state over OTLP (`http/protobuf` or `grpc`) or console output.
- **PII Protection:** Raw SMS payloads, OTPs, account numbers, and customer identifiers are **never** attached to telemetry span attributes or metric labels—only structural metadata (`slm.text.length`, `slm.entity.type`, `slm.fallback.used`, token counts).
- **Log Correlation:** [`_JsonFormatter`](../src/slm_sms/core/logging.py) injects active `trace_id`, `span_id`, and `trace_flags` directly into structured JSON logs.
