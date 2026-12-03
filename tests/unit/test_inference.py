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
    saved_tok_dir = Path("output/qwen-sms-lora/runs/20261202_183039")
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
