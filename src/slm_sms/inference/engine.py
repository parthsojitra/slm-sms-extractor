"""Inference engine for high-reliability SMS entity extraction."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import torch
from opentelemetry.trace import Status, StatusCode
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

from slm_sms.core.config import settings, to_relative_path
from slm_sms.core.logging import get_logger
from slm_sms.core.telemetry import get_metrics, get_tracer
from slm_sms.data.schema import SMSEntity
from slm_sms.models.model_loader import (
    clear_device_cache,
    get_device_and_dtype,
    load_model,
    resolve_adapter_path,
)

logger = get_logger(__name__)

# Default model revision — override via SLM_MODEL_REVISION env-var or constructor arg.
# Pin to a known-good commit hash in production to prevent supply-chain risk.
_DEFAULT_REVISION: str | None = None


class SMSExtractorEngine:
    """Production inference engine for extracting structured entities from SMS messages."""

    SYSTEM_PROMPT = "Extract structured JSON from SMS. Output valid JSON only."

    def __init__(
        self,
        model_id_or_path: str = "Qwen/Qwen3.5-4B",
        adapter_path: str | None = None,
        device: str | None = None,
        torch_dtype: torch.dtype | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.01,
        top_p: float = 0.95,
        model_revision: str | None = _DEFAULT_REVISION,
        enable_thinking: bool = False,
        use_4bit: bool = False,
        default_batch_size: int | None = None,
    ):
        self.model_id_or_path = (
            to_relative_path(model_id_or_path)
            if Path(model_id_or_path).exists()
            else model_id_or_path
        ) or model_id_or_path
        self.adapter_path = resolve_adapter_path(adapter_path)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.model_revision = model_revision
        self.enable_thinking = enable_thinking
        self.use_4bit = use_4bit

        detected_dev, detected_dtype, _ = get_device_and_dtype()
        self.device = torch.device(device) if device else detected_dev
        self.dtype = torch_dtype or detected_dtype
        self.default_batch_size = default_batch_size or (2 if self.device.type == "mps" else 8)

        self.tokenizer: PreTrainedTokenizer | None = None
        self.model: PreTrainedModel | PeftModel | None = None
        self._load_engine()

    def _load_engine(self) -> None:
        """Load tokenizer, base model, and optional LoRA adapter."""
        tracer = get_tracer(__name__)
        with tracer.start_as_current_span("slm.engine.load") as span:
            span.set_attribute("slm.model.id", self.model_id_or_path)
            span.set_attribute("slm.device", str(self.device))
            span.set_attribute("slm.has_adapter", bool(self.adapter_path))

            logger.info(
                "Loading inference engine",
                extra={
                    "base_model": self.model_id_or_path,
                    "revision": self.model_revision,
                    "adapter": self.adapter_path,
                },
            )

            try:
                tokenizer_source = self.adapter_path or self.model_id_or_path
                self.tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_source,
                    trust_remote_code=True,
                    use_fast=True,
                    revision=self.model_revision,
                )
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                if getattr(self, "use_4bit", False):
                    base_model = load_model(
                        model_id=self.model_id_or_path,
                        use_4bit=True,
                        torch_dtype=self.dtype,
                        revision=self.model_revision,
                    )
                else:
                    base_model = AutoModelForCausalLM.from_pretrained(
                        self.model_id_or_path,
                        torch_dtype=self.dtype,
                        trust_remote_code=True,
                        low_cpu_mem_usage=True,
                        revision=self.model_revision,
                    )

                if self.adapter_path and Path(self.adapter_path).exists():
                    logger.info("Loading LoRA adapter", extra={"adapter_path": self.adapter_path})
                    self.model = PeftModel.from_pretrained(base_model, self.adapter_path)
                else:
                    self.model = base_model

                if not getattr(self, "use_4bit", False):
                    self.model.to(self.device)
                self.model.eval()
                span.set_attribute("slm.model.loaded", True)
                logger.info(
                    "Inference engine ready",
                    extra={"device": str(self.device), "dtype": str(self.dtype)},
                )
            except Exception as exc:
                span.set_attribute("slm.model.loaded", False)
                span.record_exception(exc)
                logger.warning(
                    "Model weights could not be loaded — operating in regex-fallback mode",
                    extra={"error": str(exc)},
                )
                self.model = None
                self.tokenizer = None

    def release(self) -> None:
        """Unload model/tokenizer references and release device allocator caches."""
        self.model = None
        self.tokenizer = None
        clear_device_cache()

    @staticmethod
    def _is_oom_error(exc: Exception) -> bool:
        oom_cls = getattr(torch, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        return "out of memory" in str(exc).lower()

    def _empty_active_device_cache(self) -> None:
        dev_type = getattr(getattr(self, "device", None), "type", "cpu")
        if dev_type == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif dev_type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Prompt helpers
    # ------------------------------------------------------------------

    def build_prompt_messages(self, sms_text: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": sms_text.strip()},
        ]

    def format_prompt(self, messages: list[dict[str, str]]) -> str:
        """Render chat messages for generation, honoring ``enable_thinking`` when supported."""
        assert self.tokenizer is not None
        use_thinking = getattr(self, "enable_thinking", False)
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=use_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    # ------------------------------------------------------------------
    # Regex fallback
    # ------------------------------------------------------------------

    def _fallback_regex_extraction(self, text: str) -> SMSEntity:
        """Resilient rule-based fallback for real Indian SMS if model output fails."""
        lower = text.lower()

        spam_markers = [
            "win real cash",
            "pre-approved",
            "click bit.ly",
            "guaranteed return",
            "bit.ly/",
            "tinyurl.com/",
            "wa.me/",
            "t.me/",
            "update kyc",
            "kyc pending",
            "pending kyc",
            "will be blocked",
            "account suspended",
            "disconnected tonight",
            "claim your prize",
            "lottery",
            "customs fee",
        ]
        info_markers = [
            "failed",
            "declined",
            "unsuccessful",
            "could not be processed",
            "pre-debit",
            "upcoming mandate",
            "e-mandate",
            "autopay reminder",
            "will be debited",
            "limit enhanced",
            "balance enquiry",
            "available balance",
            "cheque no",
            "kyc verified",
        ]

        sms_type = "info"
        is_spam = False
        if any(w in lower for w in spam_markers):
            sms_type = "spam"
            is_spam = True
        elif (
            "otp" in lower
            or "verification code" in lower
            or "one time password" in lower
            or "one-time password" in lower
        ):
            sms_type = "otp"
        elif any(w in lower for w in info_markers):
            sms_type = "info"
        elif "refund" in lower or "reversed" in lower or "cashback credited" in lower:
            sms_type = "refund" if "refund" in lower or "reversed" in lower else "credit"
        elif any(w in lower for w in ("debited", "spent", "paid", "wdl", "withdrawn", "charged")):
            sms_type = "debit"
        elif any(w in lower for w in ("credited", "salary", "cashback", "received", "deposited")):
            sms_type = "credit"
        elif any(w in lower for w in ("bill", "due date", "statement", "min due")):
            sms_type = "bill"

        amt_match = re.search(
            r"(?:(rs\.?|inr|₹|usd|eur|gbp|aed|sgd)\s*([\d,]+(?:\.\d{1,2})?))|(?:([\d,]+(?:\.\d{1,2})?)\s*/-)",
            text,
            re.IGNORECASE,
        )
        amount = None
        currency = None
        if amt_match:
            raw_curr = amt_match.group(1) or "INR"
            raw_num = amt_match.group(2) or amt_match.group(3)
            try:
                amount = float(raw_num.replace(",", ""))
                currency = (
                    "INR"
                    if raw_curr.lower().rstrip(".") in ("rs", "inr", "₹")
                    else raw_curr.upper()
                )
            except (ValueError, AttributeError):
                amount = None
                currency = None

        acc_match = re.search(
            r"(?:a/?c\s*(?:no\.?)?\s*(?:ending(?:\s+with)?\s+|[*xX.]+)?|(?:card|acct|ac)\s*(?:no\.?)?\s*(?:ending(?:\s+with)?\s+|[*xX.]+)?|[*]{2,}|\.{2,}|x{1,4}|ending(?:\s+with)?\s+)(\d{3,6})\b",
            text,
            re.IGNORECASE,
        )
        account = acc_match.group(1) if acc_match else None

        ref_match = re.search(
            r"(?:upi\s*ref(?:\s*no\.?)?|utr|ref(?:erence)?(?:\s*no\.?|\s*id)?|txnid|order\s*#?)\s*[:#-]?\s*([A-Za-z0-9]{6,20})",
            text,
            re.IGNORECASE,
        )
        reference_id = ref_match.group(1) if ref_match else None

        otp_match = re.search(
            r"\b(\d{4,8})\b\s+is\s+(?:(?:your|the|a)\s+)?(?:secret\s+|one[-\s]time\s+)?(?:otp|password|code|verification)",
            text,
            re.IGNORECASE,
        )
        if not otp_match:
            otp_match = re.search(
                r"(?:otp|code|password)\s+(?:is|:)?\s*(\d{4,8})\b",
                text,
                re.IGNORECASE,
            )
        otp = otp_match.group(1) if otp_match else None

        return SMSEntity(
            type=sms_type,
            amount=amount,
            currency=currency,
            account=account,
            reference_id=reference_id,
            otp=otp,
            spam=is_spam,
        )

    # ------------------------------------------------------------------
    # Single inference
    # ------------------------------------------------------------------

    def extract(self, sms_text: str) -> dict[str, Any]:
        """Extract structured entity from a single SMS text.

        This is a **synchronous, blocking** call — callers in async contexts
        must offload it via ``run_in_executor_with_context``.

        Returns dict with keys: entity, latency_ms, fallback_used.
        """
        start_time = time.perf_counter()
        tracer = get_tracer(__name__)
        otel_metrics = get_metrics()
        model_id = getattr(self, "model_id_or_path", settings.model_id)

        with tracer.start_as_current_span("slm.engine.extract") as span:
            # Never store raw SMS content or OTPs on telemetry attributes (PII-safe)
            span.set_attribute("gen_ai.request.model", model_id)
            span.set_attribute("slm.text.length", len(sms_text))

            if self.model is None or self.tokenizer is None:
                with tracer.start_as_current_span("slm.fallback.regex") as fb_span:
                    fb_span.set_attribute("slm.fallback.reason", "model_unloaded")
                    entity = self._fallback_regex_extraction(sms_text)

                latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                span.set_attribute("slm.fallback.used", True)
                span.set_attribute("slm.entity.type", entity.type)

                otel_metrics.fallback_total.add(1, attributes={"reason": "model_unloaded"})
                otel_metrics.requests_total.add(
                    1,
                    attributes={
                        "operation": "single",
                        "mode": "fallback",
                        "status": "ok",
                        "entity_type": entity.type,
                    },
                )
                otel_metrics.inference_duration_ms.record(
                    latency_ms, attributes={"operation": "single", "mode": "fallback"}
                )
                return {
                    "entity": entity.to_dict(),
                    "latency_ms": latency_ms,
                    "fallback_used": True,
                }

            messages = self.build_prompt_messages(sms_text)
            formatted_prompt = self.format_prompt(messages)

            inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)
            input_len = int(inputs.input_ids.shape[1])

            with tracer.start_as_current_span("slm.llm.generate") as gen_span:
                gen_span.set_attribute("gen_ai.request.model", model_id)
                gen_span.set_attribute("gen_ai.request.max_tokens", self.max_new_tokens)
                gen_span.set_attribute("gen_ai.usage.input_tokens", input_len)

                with torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        temperature=self.temperature if self.temperature > 0 else None,
                        do_sample=self.temperature > 0,
                        top_p=self.top_p if self.temperature > 0 else None,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )

                gen_tokens = outputs[0][input_len:]
                output_len = int(gen_tokens.shape[0])
                gen_span.set_attribute("gen_ai.usage.output_tokens", output_len)
                raw_response = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

            del inputs, outputs, gen_tokens
            self._empty_active_device_cache()

            otel_metrics.input_tokens_total.add(input_len, attributes={"operation": "single"})
            otel_metrics.output_tokens_total.add(output_len, attributes={"operation": "single"})

            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

            fallback_used = False
            with tracer.start_as_current_span("slm.entity.parse") as parse_span:
                try:
                    entity = SMSEntity.from_raw_text(raw_response)
                    parse_span.set_attribute("slm.parse.valid", True)
                except Exception as exc:
                    parse_span.set_attribute("slm.parse.valid", False)
                    parse_span.record_exception(exc)
                    parse_span.set_status(Status(StatusCode.ERROR, "JSON parse error"))
                    logger.warning(
                        "Failed to parse LLM JSON — using regex fallback",
                        extra={"error": str(exc)},
                    )
                    with tracer.start_as_current_span("slm.fallback.regex") as fb_span:
                        fb_span.set_attribute("slm.fallback.reason", "parse_error")
                        entity = self._fallback_regex_extraction(sms_text)
                    fallback_used = True
                    otel_metrics.fallback_total.add(1, attributes={"reason": "parse_error"})

            mode = "fallback" if fallback_used else "model"
            span.set_attribute("slm.fallback.used", fallback_used)
            span.set_attribute("slm.entity.type", entity.type)

            otel_metrics.requests_total.add(
                1,
                attributes={
                    "operation": "single",
                    "mode": mode,
                    "status": "ok",
                    "entity_type": entity.type,
                },
            )
            otel_metrics.inference_duration_ms.record(
                latency_ms, attributes={"operation": "single", "mode": mode}
            )

            return {
                "entity": entity.to_dict(),
                "latency_ms": latency_ms,
                "fallback_used": fallback_used,
            }

    # ------------------------------------------------------------------
    # Batch inference — native GPU batching
    # ------------------------------------------------------------------

    def _run_batch_generate(self, chunk_texts: list[str]) -> tuple[list[str], int, int]:
        """Run one micro-batch forward pass and decode generated completions."""
        assert self.tokenizer is not None and self.model is not None
        prompts = [self.format_prompt(self.build_prompt_messages(t)) for t in chunk_texts]

        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)
        self.tokenizer.padding_side = original_padding_side

        prompt_width = int(inputs.input_ids.shape[1])
        chunk_input_tokens = int(inputs.attention_mask.sum().item())

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature if self.temperature > 0 else None,
                do_sample=self.temperature > 0,
                top_p=self.top_p if self.temperature > 0 else None,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        chunk_output_tokens = int(sum(max(0, len(seq) - prompt_width) for seq in outputs))
        raw_responses = [
            self.tokenizer.decode(seq[prompt_width:], skip_special_tokens=True).strip()
            for seq in outputs
        ]
        del inputs, outputs
        self._empty_active_device_cache()
        return raw_responses, chunk_input_tokens, chunk_output_tokens

    def extract_batch(
        self,
        sms_texts: list[str],
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]:
        """Extract entities from multiple SMS texts using memory-safe micro-batching.

        Automatically chunks prompts (default 2 on MPS, 8 on CUDA/CPU) and falls back
        to sequential single-item generation if an out-of-memory condition occurs.
        """
        if not sms_texts:
            return []

        start_time = time.perf_counter()
        tracer = get_tracer(__name__)
        otel_metrics = get_metrics()
        model_id = getattr(self, "model_id_or_path", settings.model_id)
        batch_len = len(sms_texts)

        with tracer.start_as_current_span("slm.engine.extract_batch") as span:
            span.set_attribute("gen_ai.request.model", model_id)
            span.set_attribute("slm.batch.size", batch_len)

            if self.model is None or self.tokenizer is None:
                results: list[dict[str, Any]] = []
                with tracer.start_as_current_span("slm.fallback.regex") as fb_span:
                    fb_span.set_attribute("slm.fallback.reason", "model_unloaded")
                    for text in sms_texts:
                        item_start = time.perf_counter()
                        entity = self._fallback_regex_extraction(text)
                        item_ms = round((time.perf_counter() - item_start) * 1000, 2)
                        otel_metrics.requests_total.add(
                            1,
                            attributes={
                                "operation": "batch",
                                "mode": "fallback",
                                "status": "ok",
                                "entity_type": entity.type,
                            },
                        )
                        results.append(
                            {
                                "entity": entity.to_dict(),
                                "latency_ms": item_ms,
                                "fallback_used": True,
                            }
                        )

                total_ms = round((time.perf_counter() - start_time) * 1000, 2)
                span.set_attribute("slm.fallback.used", True)
                otel_metrics.fallback_total.add(batch_len, attributes={"reason": "model_unloaded"})
                otel_metrics.batch_size.record(batch_len, attributes={"mode": "fallback"})
                otel_metrics.inference_duration_ms.record(
                    total_ms, attributes={"operation": "batch", "mode": "fallback"}
                )
                return results

            dev_type = getattr(getattr(self, "device", None), "type", "cpu")
            default_bs = getattr(self, "default_batch_size", 2 if dev_type == "mps" else 8)
            chunk_size = max(1, batch_size if batch_size is not None else default_bs)

            raw_responses: list[str] = []
            total_input_tokens = 0
            total_output_tokens = 0

            with tracer.start_as_current_span("slm.llm.generate_batch") as gen_span:
                gen_span.set_attribute("gen_ai.request.model", model_id)
                gen_span.set_attribute("gen_ai.request.max_tokens", self.max_new_tokens)

                for start_idx in range(0, batch_len, chunk_size):
                    chunk = sms_texts[start_idx : start_idx + chunk_size]
                    try:
                        chunk_resps, in_toks, out_toks = self._run_batch_generate(chunk)
                        raw_responses.extend(chunk_resps)
                        total_input_tokens += in_toks
                        total_output_tokens += out_toks
                    except Exception as exc:
                        if not (self._is_oom_error(exc) and len(chunk) > 1):
                            raise
                        logger.warning(
                            "Batch chunk hit device OOM — retrying sequentially",
                            extra={"chunk_size": len(chunk)},
                        )
                        clear_device_cache()
                        for item in chunk:
                            item_resps, in_toks, out_toks = self._run_batch_generate([item])
                            raw_responses.extend(item_resps)
                            total_input_tokens += in_toks
                            total_output_tokens += out_toks

                gen_span.set_attribute("gen_ai.usage.input_tokens", total_input_tokens)
                gen_span.set_attribute("gen_ai.usage.output_tokens", total_output_tokens)

            otel_metrics.input_tokens_total.add(
                total_input_tokens, attributes={"operation": "batch"}
            )
            otel_metrics.output_tokens_total.add(
                total_output_tokens, attributes={"operation": "batch"}
            )

            total_latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
            per_item_latency = round(total_latency_ms / batch_len, 2)

            results = []
            fallback_count = 0
            for i, (raw_response, orig_text) in enumerate(zip(raw_responses, sms_texts)):
                fallback_used = False
                try:
                    entity = SMSEntity.from_raw_text(raw_response)
                except Exception as exc:
                    logger.warning(
                        "Batch item parse failed — using regex fallback",
                        extra={"index": i, "error": str(exc)},
                    )
                    entity = self._fallback_regex_extraction(orig_text)
                    fallback_used = True
                    fallback_count += 1

                item_mode = "fallback" if fallback_used else "model"
                otel_metrics.requests_total.add(
                    1,
                    attributes={
                        "operation": "batch",
                        "mode": item_mode,
                        "status": "ok",
                        "entity_type": entity.type,
                    },
                )
                results.append(
                    {
                        "entity": entity.to_dict(),
                        "latency_ms": per_item_latency,
                        "fallback_used": fallback_used,
                    }
                )

            if fallback_count > 0:
                otel_metrics.fallback_total.add(
                    fallback_count, attributes={"reason": "parse_error"}
                )

            span.set_attribute("slm.fallback.count", fallback_count)
            otel_metrics.batch_size.record(batch_len, attributes={"mode": "model"})
            otel_metrics.inference_duration_ms.record(
                total_latency_ms, attributes={"operation": "batch", "mode": "model"}
            )
            return results
