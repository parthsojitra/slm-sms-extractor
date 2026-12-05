"""Tests for inference engine fallback parser, metrics calculation, and FastAPI endpoints."""

from fastapi.testclient import TestClient

from slm_sms.inference.engine import SMSExtractorEngine
from slm_sms.inference.server import app
from slm_sms.training.metrics import compute_extraction_metrics


def test_fallback_regex_extractor():
    engine_stub = SMSExtractorEngine.__new__(SMSExtractorEngine)

    # Test debit SMS
    debit_sms = "[VM-HDFCBK] Rs.1,450.00 debited from A/c **4821 on 23-11-26 to swiggy@axisbank. Avl Bal: Rs.34,210.50."
    res = engine_stub._fallback_regex_extraction(debit_sms)
    assert res.type == "debit"
    assert res.amount == 1450.0
    assert res.account == "4821"
    assert res.spam is False

    # Test OTP SMS
    otp_sms = (
        "489201 is your secret OTP for transaction of Rs.2,499.00 on your Axis Bank Card **7712."
    )
    res_otp = engine_stub._fallback_regex_extraction(otp_sms)
    assert res_otp.type == "otp"
    assert res_otp.otp == "489201"
    assert res_otp.amount == 2499.0
    assert res_otp.account == "7712"

    # Test Spam SMS
    spam_sms = "Congratulations! Pre-approved personal loan of Rs.5,00,000 without income proof. Click bit.ly/loan123"
    res_spam = engine_stub._fallback_regex_extraction(spam_sms)
    assert res_spam.type == "spam"
    assert res_spam.amount == 500000.0
    assert res_spam.spam is True


def test_metrics_computation():
    predictions = [
        '{"type":"debit","amount":1450.0,"currency":"INR","merchant":"swiggy@axisbank","account":"4821","spam":false}',
        '{"type":"otp","amount":2499.0,"currency":"INR","merchant":"ZOMATO","account":"7712","otp":"489201","spam":false}',
    ]
    ground_truths = [
        {
            "type": "debit",
            "amount": 1450.0,
            "currency": "INR",
            "merchant": "swiggy@axisbank",
            "account": "4821",
            "spam": False,
        },
        {
            "type": "otp",
            "amount": 2499.0,
            "currency": "INR",
            "merchant": "ZOMATO",
            "account": "7712",
            "otp": "489201",
            "spam": False,
        },
    ]
    report = compute_extraction_metrics(predictions, ground_truths)
    assert report.total_samples == 2
    assert report.valid_json_count == 2
    assert report.json_validity_rate == 1.0
    assert report.type_accuracy == 1.0
    assert report.amount_accuracy == 1.0
    assert report.merchant_accuracy == 1.0
    assert report.account_accuracy == 1.0


def test_fastapi_server_endpoints():
    # Use `with` so the lifespan context manager runs (SLM_LAZY_LOAD=true avoids model download)
    import os

    os.environ["SLM_LAZY_LOAD"] = "true"

    with TestClient(app) as client:
        # Test root endpoint
        res_root = client.get("/")
        assert res_root.status_code == 200
        data = res_root.json()
        assert data["status"] == "online"

        # Test liveness probe — always 200
        res_live = client.get("/health/live")
        assert res_live.status_code == 200
        assert res_live.json()["status"] == "alive"

        # Test legacy /health — always 200
        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert res_health.json()["status"] == "healthy"

        # Test readiness probe — 503 when engine not loaded (lazy mode)
        res_ready = client.get("/health/ready")
        assert res_ready.status_code == 503


def test_format_prompt_disables_qwen_thinking_and_handles_legacy_tokenizers():
    """Verify Qwen3.5 chat template uses enable_thinking=False while supporting legacy mocks."""
    from pathlib import Path

    from transformers import AutoTokenizer

    engine_stub = SMSExtractorEngine.__new__(SMSExtractorEngine)
    engine_stub.enable_thinking = False
    msgs = engine_stub.build_prompt_messages("[VM-HDFCBK] Rs.100 debited from A/c **1234.")

    class _QwenLikeTokenizer:
        def apply_chat_template(
            self,
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        ):
            assert tokenize is False
            assert add_generation_prompt is True
            return (
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                if not enable_thinking
                else "<|im_start|>assistant\n<think>\n"
            )

    engine_stub.tokenizer = _QwenLikeTokenizer()
    assert engine_stub.format_prompt(msgs).endswith("<think>\n\n</think>\n\n")

    class _LegacyTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return f"PROMPT:{messages[-1]['content']}"

    engine_stub.tokenizer = _LegacyTokenizer()
    assert engine_stub.format_prompt(msgs) == "PROMPT:[VM-HDFCBK] Rs.100 debited from A/c **1234."

    # Also verify against the saved Qwen3.5 tokenizer when present on disk
    saved_tok_dir = Path("output/qwen-sms-qlora/runs/20261202_183039")
    if (saved_tok_dir / "tokenizer_config.json").exists():
        engine_stub.tokenizer = AutoTokenizer.from_pretrained(saved_tok_dir)
        rendered = engine_stub.format_prompt(msgs)
        assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_extract_batch_slices_left_padded_prompts_cleanly():
    """Verify extract_batch slices generated tokens from input width rather than unpadded length."""
    import torch

    class _BatchTokenizer:
        pad_token_id = 0
        eos_token_id = 2
        padding_side = "right"

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        ):
            return messages[1]["content"]

        def __call__(self, prompts, **_kwargs):
            # Item 0 left-padded (len 2 active + 2 pad -> width 4); Item 1 full width 4
            ids = torch.tensor([[0, 0, 10, 11], [20, 21, 22, 23]])
            mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])

            class _Batch(dict):
                def __init__(self):
                    super().__init__(input_ids=ids, attention_mask=mask)
                    self.input_ids = ids
                    self.attention_mask = mask

                def to(self, _dev):
                    return self

            return _Batch()

        def decode(self, tokens, skip_special_tokens=True):
            # Prompt token 10/11 must NOT appear in decoded generated tokens (99 = valid marker)
            toks = tokens.tolist()
            assert 10 not in toks and 11 not in toks and 20 not in toks
            return '{"type":"debit","amount":100.0,"account":"1234","spam":false}'

    class _BatchModel:
        def generate(self, **kwargs):
            # 4 prompt tokens + 2 generated tokens
            return torch.tensor([[0, 0, 10, 11, 99, 2], [20, 21, 22, 23, 99, 2]])

    engine_stub = SMSExtractorEngine.__new__(SMSExtractorEngine)
    engine_stub.model_id_or_path = "Qwen/Qwen3.5-4B"
    engine_stub.device = torch.device("cpu")
    engine_stub.max_new_tokens = 128
    engine_stub.temperature = 0.0
    engine_stub.top_p = 0.95
    engine_stub.enable_thinking = False
    engine_stub.tokenizer = _BatchTokenizer()
    engine_stub.model = _BatchModel()

    results = engine_stub.extract_batch(["short", "much longer sms text"])
    assert len(results) == 2
    assert all(r["fallback_used"] is False for r in results)
    assert all(r["entity"]["amount"] == 100.0 for r in results)


def test_production_regex_fallback_and_strict_metrics():
    """Verify production fallback classification (failed txns, phishing, FX) and metrics fixes."""
    engine_stub = SMSExtractorEngine.__new__(SMSExtractorEngine)

    failed_sms = (
        "Transaction of Rs.1,499 at Zomato on HDFC Bank Card x4821 FAILED. No amount debited."
    )
    failed_res = engine_stub._fallback_regex_extraction(failed_sms)
    assert failed_res.type == "info"
    assert failed_res.amount == 1499.0
    assert failed_res.account == "4821"

    fx_sms = "International spend: USD 19.99 debited on Card XX9012 at OPENAI. Ref: TXN882190"
    fx_res = engine_stub._fallback_regex_extraction(fx_sms)
    assert fx_res.type == "debit"
    assert fx_res.currency == "USD"
    assert fx_res.amount == 19.99
    assert fx_res.account == "9012"
    assert fx_res.reference_id == "TXN882190"

    kyc_sms = (
        "Urgent: Your PAN & KYC pending! Account will be blocked today, update at tinyurl.com/kyc1"
    )
    kyc_res = engine_stub._fallback_regex_extraction(kyc_sms)
    assert kyc_res.type == "spam"
    assert kyc_res.spam is True

    # Invalid JSON & missing merchant must NOT inflate field accuracies
    report = compute_extraction_metrics(
        predictions=[
            "NOT VALID JSON",
            '{"type":"debit","amount":500.0,"currency":"INR","merchant":null,"account":"4821","reference_id":"412345678901","date_time":"05-12-26","spam":false}',
        ],
        ground_truths=[
            {
                "type": "debit",
                "amount": 100.0,
                "currency": "INR",
                "merchant": "Swiggy",
                "account": "1111",
                "reference_id": "999999999999",
                "date_time": "04-12-26",
                "spam": False,
            },
            {
                "type": "debit",
                "amount": 500.0,
                "currency": "INR",
                "merchant": "-",
                "account": "4821",
                "reference_id": "412345678901",
                "date_time": "05-12-26",
                "spam": False,
            },
        ],
    )
    assert report.valid_json_count == 1
    assert report.amount_accuracy == 0.5
    assert report.account_accuracy == 0.5
    assert report.merchant_accuracy == 0.0
    assert report.reference_id_accuracy == 0.5
    assert report.date_time_accuracy == 0.5
    assert report.per_type_accuracy["debit"] == 0.5


def test_extract_batch_micro_batching_oom_backoff_and_release():
    """Verify micro-batching chunks prompts, falls back to batch_size=1 on OOM, and releases model."""
    import torch

    call_sizes: list[int] = []

    class _ChunkTokenizer:
        pad_token_id = 0
        eos_token_id = 2
        padding_side = "right"

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        ):
            return messages[1]["content"]

        def __call__(self, prompts, **_kwargs):
            n = len(prompts)
            ids = torch.tensor([[10, 11]] * n)
            mask = torch.ones_like(ids)

            class _Batch(dict):
                def __init__(self):
                    super().__init__(input_ids=ids, attention_mask=mask)
                    self.input_ids = ids
                    self.attention_mask = mask

                def to(self, _dev):
                    return self

            return _Batch()

        def decode(self, _tokens, skip_special_tokens=True):
            return '{"type":"debit","amount":100.0,"account":"1234","spam":false}'

    class _OomOnMultiModel:
        def generate(self, input_ids, **_kwargs):
            n = int(input_ids.shape[0])
            call_sizes.append(n)
            if n > 1:
                raise RuntimeError("MPS backend out of memory")
            return torch.tensor([[10, 11, 99, 2]])

    engine = SMSExtractorEngine.__new__(SMSExtractorEngine)
    engine.model_id_or_path = "Qwen/Qwen3.5-4B"
    engine.device = torch.device("cpu")
    engine.max_new_tokens = 128
    engine.temperature = 0.0
    engine.top_p = 0.95
    engine.enable_thinking = False
    engine.tokenizer = _ChunkTokenizer()
    engine.model = _OomOnMultiModel()

    results = engine.extract_batch(["sms 1", "sms 2", "sms 3"], batch_size=2)
    assert len(results) == 3
    assert all(r["fallback_used"] is False for r in results)
    # Chunk [0,1] attempted size=2 -> OOM -> retried 1+1; chunk [2] ran size=1
    assert call_sizes == [2, 1, 1, 1]

    engine.release()
    assert engine.model is None
    assert engine.tokenizer is None
