# Understanding the LLM & Qwen3.5 Architecture

This guide explains how Large/Small Language Models work from first principles and walks through the exact **Qwen3.5-4B** hybrid architecture, **chat template token formatting**, **4-bit NF4 quantization**, and **LoRA low-rank adaptation** used in this project.

---

## 1. End-to-End Inference Flow: Text In, JSON Out

```mermaid
flowchart LR
    RAW["Raw SMS + System Prompt"] --> TPL["Chat Template (<|im_start|> ... <|im_end|> + <think></think>)"]
    TPL --> TOK["Tokenizer (vocab_size = 248,320 -> Token IDs)"]
    TOK --> EMB["Embedding Matrix (248,320 x 2,560)"]
    EMB --> STACK["32 Hybrid Transformer Blocks (24 GatedDeltaNet + 8 GQA)"]
    STACK --> NORM["Final RMSNorm (eps = 1e-6)"]
    NORM --> HEAD["Tied LM Head (2,560 -> 248,320 Logits)"]
    HEAD --> DEC["Autoregressive Sampling / Greedy Decode (Next Token)"]
```

1. **Tokenization:** Text is split into subword integer IDs from Qwen3.5's `248,320`-token vocabulary (larger vocabuaries encode numbers, URLs, Indian merchant handles like `swiggy@axisbank`, and punctuation compactly).
2. **Embeddings:** Each token ID looks up a `2,560`-dimensional vector (`hidden_size = 2560`).
3. **Hidden Layer Stack:** Vectors pass sequentially through **`32` layers**, each containing a sequence-mixing block (attention) + residual connection + `RMSNorm`, followed by a feed-forward **SwiGLU MLP** + residual connection.
4. **LM Head (`tie_word_embeddings = true`):** Projects the final token's `2,560`-dim hidden vector back to `248,320` logits over the vocabulary without storing a separate unembedding matrix.
5. **Autoregressive Loop:** One token is generated per forward step (`{`, `"type"`, `:`, `"debit"`, ...) until `<|im_end|>` (`eos_token_id`) or `max_new_tokens` is reached.

---

## 2. Qwen3.5-4B Hybrid Architecture (`3:1` GatedDeltaNet + GQA)

Unlike classical GPT/Qwen2.5 models where every layer uses standard softmax attention, **`Qwen3.5-4B`** (`Qwen3_5TextConfig`) uses a **`3:1` hybrid architecture** across `32` total layers (verified directly from the cached model config):

```mermaid
flowchart TD
    subgraph RepeatBlock ["Repeated 8 Times (4 Layers per Group x 8 = 32 Total Layers)"]
        L1["Layer 4k+0: GatedDeltaNet (Linear Attention) + SwiGLU MLP"] --> L2["Layer 4k+1: GatedDeltaNet (Linear Attention) + SwiGLU MLP"]
        L2 --> L3["Layer 4k+2: GatedDeltaNet (Linear Attention) + SwiGLU MLP"]
        L3 --> L4["Layer 4k+3: Full Attention (GQA) + SwiGLU MLP"]
    end
```

### Exact Verified Qwen3.5-4B Specifications

| Component | Exact Value (`Qwen/Qwen3.5-4B`) | Meaning |
|---|---|---|
| Total Layers (`num_hidden_layers`) | `32` | `24` GatedDeltaNet + `8` Full Attention |
| Hidden Dimension (`hidden_size`) | `2,560` | Width of residual stream between layers |
| MLP Intermediate Size (`intermediate_size`) | `9,216` | Expansion width inside SwiGLU (`~3.6x` hidden) |
| Vocabulary Size (`vocab_size`) | `248,320` | Multilingual + symbol subword tokens (`tie_word_embeddings: true`) |
| Max Context (`max_position_embeddings`) | `262,144` (`256K`) | Native context length |
| Full-Attention Query Heads | `16` (`head_dim = 256`) | Queries in the `8` full-attention layers |
| Full-Attention KV Heads (GQA) | `4` (`4:1` ratio) | Each Key/Value head is shared across `4` Query heads |
| GatedDeltaNet Heads | `16` Key heads, `32` Value heads (`dim = 128`) | Linear-time recurrent attention heads |
| Causal Conv Kernel (`linear_conv_kernel_dim`) | `4` | Short local convolution before delta rule update |

### A. Full Grouped-Query Attention (GQA) — `8` Layers (Layers `3, 7, 11, ..., 31`)
Standard multi-head attention stores separate Keys (`K`) and Values (`V`) per query head, making KV cache memory grow rapidly with sequence length. **GQA** keeps `16` Query heads (`q_proj`) while sharing only `4` Key/Value head pairs (`k_proj`, `v_proj`), cutting KV cache size by **`4x`** while keeping exact pairwise token retrieval (`1,450.00` or `**4821` retrieved verbatim from the SMS anywhere in context). Output flows through `o_proj`.

### B. GatedDeltaNet (Linear Attention) — `24` Layers
`75%` of Qwen3.5's layers use **GatedDeltaNet** rather than $O(N^2)$ softmax attention:
- Maintains a fixed-size recurrent state matrix per layer instead of an expanding KV cache across all tokens.
- Uses a short causal 1D convolution (`kernel = 4`) plus gated delta-rule updates controlled by five linear projections per layer:
  - `in_proj_qkv`: projects hidden states into queries, keys, and values.
  - `in_proj_z`: computes gating features controlling output modulation.
  - `in_proj_a`, `in_proj_b`: compute fast learnable decay/update gates for overwriting vs retaining recurrent state.
  - `out_proj`: maps the linear-attention output back to `hidden_size` (`2,560`).

> **Why this matters for fine-tuning:** Adapting **only** `q_proj`/`v_proj` misses all `24` GatedDeltaNet layers (`75%` of the model's sequence mixers). Setting `target_modules: "all-linear"` adapts all `GQA`, `GatedDeltaNet`, and `SwiGLU MLP` linear layers together.

### C. SwiGLU Feed-Forward MLP — All `32` Layers
Each layer ends with a gated MLP block (`gate_proj`, `up_proj`, `down_proj`):
$$\text{MLP}(x) = W_{\text{down}}\big(\text{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big)$$
Whereas attention routes information **between** tokens ("which digits belong to `account` vs `reference_id`?"), the MLP transforms information **within** each token ("map extracted entities into valid JSON schema keys and categories").

---

## 3. Chat Templates, `<think>` Tags, & SFT Label Masking

### How Messages Become Model Tokens
Hugging Face tokenizers apply Jinja chat templates (`apply_chat_template`). For Qwen3.5 (`enable_thinking=False`), the training string looks conceptually like:

```text
<|im_start|>system
Extract structured JSON from SMS. Output valid JSON only.<|im_end|>
<|im_start|>user
[VM-HDFCBK] Rs.1,450.00 debited from A/c **4821...<|im_end|>
<|im_start|>assistant
<think>

</think>

{"type":"debit","amount":1450.0,"currency":"INR",...}<|im_end|>
```

### Prompt Masking (`-100`) Under `completion_only_loss=True`
Cross-entropy loss in PyTorch ignores any label position set to **`-100`**. When [`SMSTrainingPipeline._to_completion_only_dataset()`](../src/slm_sms/training/trainer.py) splits each sample into `prompt` + `completion` and TRL sets `completion_only_loss=True`:

| Sequence Region | Token Examples | Label Assigned | Trained? |
|---|---|---|---|
| System + User + `<|im_start|>assistant\n<think>\n\n</think>\n\n` | Random SMS text, UTR digits, amounts, headers | **`-100`** | **No** (loss masked out) |
| Assistant JSON + `<|im_end|>` | `{"type":"debit",...}<|im_end|>` | Exact next token ID | **Yes** (`100%` of gradients focus here) |

Without this masking, `~54%` of training loss is spent trying to predict arbitrary incoming SMS digits rather than structured JSON extraction.

### Left Padding vs Right Padding
- **Training (`tokenizer.padding_side = "right"`):** Padding tokens go at the end so batch tensors have uniform shape without shifting positional alignments.
- **Batched Inference (`extract_batch` -> `padding_side = "left"`):** Padding tokens go *before* shorter prompts so **every prompt ends cleanly at column `prompt_width - 1`**, allowing `outputs[:, prompt_width:]` to slice generated completions identically across the entire batch.

---

## 4. Quantization (`NF4`) + Double Quantization Intuition

Storing `4B` parameters takes:
- **`~16 GB`** in `FP32` (`4 bytes/param`)
- **`~8 GB`** in `FP16`/`BF16` (`2 bytes/param`)
- **`~2–2.5 GB`** in **`4-bit NF4`** (`0.5 bytes/param` + small quantization scale overhead)

How **QLoRA 4-bit NF4** works ([`model_loader.py`](../src/slm_sms/models/model_loader.py)):
1. **Block-wise Quantization:** Weight matrices are divided into small blocks (typically 64 weights), each scaled by an `absmax` scaling constant.
2. **NormalFloat4 (`nf4`):** Unlike uniform integer rounding (`INT4`), `NF4` places its `16` discrete quantization bins along quantiles of a **standard normal distribution $N(0,1)$**—matching actual pretrained neural network weight distributions with much lower reconstruction error than linear spacing.
3. **Double Quantization (`double_quant: true`):** Even the per-block FP32 scaling constants (`64` weights/constant) add memory overhead, so QLoRA quantizes those scaling constants a second time into 8-bit values, saving additional RAM (~`0.37` bits per parameter).
4. **On-the-fly Compute (`compute_dtype`):** Frozen `NF4` weights are dequantized block-by-block into `float16` or `bfloat16` only during matrix multiplications, then discarded immediately—never stored back in 16-bit permanently.

---

## 5. LoRA Math & Exact Parameter Count in Qwen3.5-4B

Rather than updating an entire $d_{\text{out}} \times d_{\text{in}}$ weight matrix $W_0$ (`frozen in 4-bit`), **LoRA (Low-Rank Adaptation)** freezes $W_0$ and learns two tiny low-rank matrices $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$ where rank $r \ll \min(d_{\text{in}}, d_{\text{out}})$:

$$y = W_0 x + \frac{\alpha}{r} \, B (A x)$$

- $A$ is initialized with random Gaussian values and $B = 0$, so at step `0` the adapted model behaves **identically** to the pretrained base model (`B @ A = 0`).
- With **`r = 16`** and **`lora_alpha = 32`**, the scaling multiplier is $\alpha / r = 32 / 16 = 2.0$.
- Only $A$ and $B$ (and their AdamW optimizer states) live in trainable memory.

### Exact Breakdown From Saved Adapter (`adapter_model.safetensors`, `r = 16`)
Inspecting our trained adapter ([`adapter_config.json`](../output/qwen-sms-qlora/runs/20261205_121713/adapter_config.json)):

| Module Group | Modules Adapted | Adapted Layer Instances | Tensor Count (`A` + `B`) |
|---|---|---|---|
| **SwiGLU MLP (`32` layers)** | `gate_proj`, `up_proj`, `down_proj` | `96` | `192` |
| **GatedDeltaNet (`24` layers)** | `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` | `120` | `240` |
| **Full GQA Attention (`8` layers)** | `q_proj`, `k_proj`, `v_proj`, `o_proj` | `32` | `64` |
| **Total (`all-linear`)** | **12 unique module types** | **`248` linear layers** | **`496` tensors (`32,464,896` trainable params, `<1%` of 4B)** |

Once training completes, `adapter_model.safetensors` is only tens of megabytes and can either be loaded dynamically on top of `Qwen/Qwen3.5-4B` or merged back permanently ($W_{\text{merged}} = W_0 + \frac{\alpha}{r} BA$) via [`scripts/export_merged_model.py`](../scripts/export_merged_model.py).

---

## 6. Decoding Mechanics: Prefill vs Decode

1. **Prefill Stage:** All input prompt tokens run in parallel through the 32 layers to populate Full-Attention KV caches (`8` layers) and GatedDeltaNet recurrent states (`24` layers).
2. **Decode Stage:** Generates tokens sequentially one token at a time using cached states under `torch.inference_mode()` (`temperature = 0.01`, `top_p = 0.95` near-greedy deterministic JSON output).
3. **Why Batch Memory Spikes:** Both KV caches and GatedDeltaNet recurrent state scale linearly with **inference batch size**. Chunking `extract_batch()` to `batch_size=2` on 16 GiB Apple Silicon (with automatic `batch_size=1` OOM backoff) keeps peak memory bounded cleanly.
