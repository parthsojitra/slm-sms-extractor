"""Unit tests for SMS data schemas and JSON serialization."""

from slm_sms.data.schema import SMSChatMessage, SMSChatSample, SMSEntity


def test_sms_entity_clean_amount():
    entity = SMSEntity(
        type="debit",
        amount="Rs. 1,450.50",
        merchant="swiggy@axisbank",
        account="**4821",
        spam=False,
    )
    assert entity.amount == 1450.50
    assert entity.account == "4821"
    assert entity.currency == "INR"
    assert entity.spam is False


def test_sms_entity_rupee_symbol():
    entity = SMSEntity(
        type="credit",
        amount="₹25,000.00",
        balance="₹1,12,000.50",
        account="XX9012",
        merchant="INFOSYS",
        spam=False,
    )
    assert entity.amount == 25000.00
    assert entity.balance == 112000.50
    assert entity.account == "9012"


def test_sms_entity_from_raw_text_json():
    raw_json = '{"type":"debit","amount":450.0,"currency":"INR","merchant":"uber.india@icici","account":"1122","spam":false}'
    entity = SMSEntity.from_raw_text(raw_json)
    assert entity.type == "debit"
    assert entity.amount == 450.0
    assert entity.merchant == "uber.india@icici"
    assert entity.account == "1122"


def test_sms_entity_from_raw_text_markdown_block():
    markdown_output = """Here is the extracted information:
```json
{
  "type": "otp",
  "amount": 2499.0,
  "currency": "INR",
  "merchant": "ZOMATO",
  "account": "7712",
  "otp": "489201",
  "spam": false
}
```
Hope that helps!"""
    entity = SMSEntity.from_raw_text(markdown_output)
    assert entity.type == "otp"
    assert entity.amount == 2499.0
    assert entity.otp == "489201"
    assert entity.merchant == "ZOMATO"


def test_sms_entity_from_raw_text_strips_think_block():
    output = (
        "<think>Parse step {draft_ignore: 123} carefully before answering.</think>\n"
        '{"type":"debit","amount":500.0,"currency":"INR","merchant":"Swiggy","account":"4821","spam":false}'
    )
    entity = SMSEntity.from_raw_text(output)
    assert entity.type == "debit"
    assert entity.amount == 500.0
    assert entity.merchant == "Swiggy"
    assert entity.account == "4821"


def test_chat_sample_structure():
    sample = SMSChatSample(
        messages=[
            SMSChatMessage(role="system", content="Extract structured JSON from SMS."),
            SMSChatMessage(role="user", content="Rs 100 debited from A/c 1234"),
            SMSChatMessage(role="assistant", content='{"type":"debit","amount":100.0}'),
        ]
    )
    dumped = sample.model_dump()
    assert len(dumped["messages"]) == 3
    assert dumped["messages"][0]["role"] == "system"
    assert dumped["messages"][1]["role"] == "user"
    assert dumped["messages"][2]["role"] == "assistant"


def test_sms_entity_production_normalization_and_braced_json():
    """Verify real-world currency/amount/account normalization and robust JSON parsing."""
    entity = SMSEntity(
        type="DEBIT",
        amount="INR 1,450/-",
        currency="Rs.",
        merchant="Test {POS}",
        account="Card 4821 (Axis)",
        spam=False,
    )
    assert entity.type == "debit"
    assert entity.amount == 1450.0
    assert entity.currency == "INR"
    assert entity.account == "4821"

    fx = SMSEntity(type="debit", amount="USD 19.99", currency="usd", merchant="OPENAI")
    assert fx.amount == 19.99
    assert fx.currency == "USD"

    raw = 'Result: {"type":"info","amount":649.0,"currency":"INR","merchant":"Cafe {North}","account":"7788","spam":false} extra'
    parsed = SMSEntity.from_raw_text(raw)
    assert parsed.type == "info"
    assert parsed.merchant == "Cafe {North}"
    assert parsed.account == "7788"
