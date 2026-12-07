# SLM-SMS Documentation & Learning Hub

Welcome to the deep-dive technical documentation for **SLM-SMS**. These guides are designed both as a reference for operating the pipeline in production and as a hands-on curriculum for understanding how Small Language Models (SLMs) are fine-tuned, evaluated, and served end to end.

---

## Documentation Map

| Document | Audience | What You Will Learn |
|---|---|---|
| [**Solution Architecture**](solution_architecture.md) | Engineers & Architects | System boundaries, offline training vs online serving planes, run versioning, API request flow, OpenTelemetry propagation, and memory-safety lifecycle |
| [**Engineering Design Decisions**](design_decisions.md) | ML Engineers & Tech Leads | Why each major technical choice was made (model selection, QLoRA, `completion_only_loss`, `enable_thinking=False`, template holdouts, micro-batch OOM backoff) and real run data |
| [**LLM & Qwen3.5 Architecture Guide**](llm_architecture_guide.md) | Learners & AI Developers | First-principles walkthrough of decoder transformers, Qwen3.5's 3:1 hybrid GatedDeltaNet + GQA architecture, chat templates, `-100` label masking, NF4 quantization, and LoRA math |
| [**Complete Parameter Reference**](parameters_reference.md) | Operators & Tuners | Every YAML, CLI, training, LoRA/QLoRA, inference, FastAPI/Gunicorn, OTel, schema, and evaluation metric parameter plus tuning playbooks |

---

## Recommended Learning Path

1. **Start with intuition ([LLM & Qwen3.5 Architecture Guide](llm_architecture_guide.md)):** Understand how tokens flow through Qwen3.5-4B (`32` layers = `24` GatedDeltaNet + `8` GQA), why `target_modules: "all-linear"` reaches all `12` projection types, and how NF4 quantization + LoRA work mathematically.
2. **Trace the system ([Solution Architecture](solution_architecture.md)):** See how [`config/`](../config/), [`src/slm_sms/`](../src/slm_sms/), [`scripts/`](../scripts/), and [`notebooks/qwen_sms_fine_tuning.ipynb`](../notebooks/qwen_sms_fine_tuning.ipynb) fit together from raw SMS generation to Gunicorn + FastAPI production serving.
3. **Study the real-world pitfalls ([Engineering Design Decisions](design_decisions.md)):** Learn why full-sequence training stalled around `84.8%` token accuracy while completion-only masking jumped to **`99.59%`**, and why disabling `<think>` output rescued JSON parsing from `0/50` to `50/50`.
4. **Master the knobs ([Complete Parameter Reference](parameters_reference.md)):** Use the parameter tables and troubleshooting recipes before scaling to new real SMS logs or larger GPUs.
