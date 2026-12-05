"""Tests for the Indian SMS synthetic dataset generator."""

import pytest

from slm_sms.data.generator import IndianSMSGenerator
from slm_sms.data.schema import SMSEntity


def test_generator_single_samples():
    gen = IndianSMSGenerator(seed=123)

    # Test debit
    text, entity = gen.generate_debit_sample()
    assert isinstance(text, str)
    assert len(text) > 10
    assert entity.type == "debit"
    assert entity.amount is not None
    assert entity.amount > 0

    # Test credit
    text, entity = gen.generate_credit_sample()
    assert entity.type in ("credit", "refund")
    assert entity.amount is not None

    # Test OTP
    text, entity = gen.generate_otp_sample()
    assert entity.type == "otp"
    assert entity.otp is not None
    assert len(entity.otp) >= 4

    # Test bill
    text, entity = gen.generate_bill_sample()
    assert entity.type == "bill"
    assert entity.amount is not None

    # Test spam
    text, entity = gen.generate_spam_sample()
    assert entity.spam is True


def test_generator_dataset_splits():
    gen = IndianSMSGenerator(seed=999)
    # Disable the class-balance guard for small test datasets
    splits = gen.generate_dataset(
        n_samples=100, val_split=0.15, test_split=0.05, min_class_fraction=0.0
    )

    assert len(splits["train"]) == 80
    assert len(splits["validation"]) == 15
    assert len(splits["test"]) == 5

    # Check each sample follows HuggingFace chat format
    for item in splits["train"]:
        assert "messages" in item
        assert len(item["messages"]) == 3
        # Verify assistant output is valid SMSEntity JSON
        assistant_json = item["messages"][2]["content"]
        entity = SMSEntity.from_raw_text(assistant_json)
        assert isinstance(entity.type, str)


def test_generator_class_balance_guard():
    """generate_dataset should raise ValueError when a class is severely underrepresented."""
    gen = IndianSMSGenerator(seed=999)
    # At 100 samples, 'bill' and 'spam' are ~8 % each — well above 15 % floor
    with pytest.raises(ValueError, match="below the"):
        gen.generate_dataset(n_samples=100, min_class_fraction=0.15)


def test_generator_indian_number_format():
    """_format_indian must use lakh/crore grouping, not Western grouping."""
    gen = IndianSMSGenerator(seed=0)
    cases = [
        (500.0, "500.00"),
        (1450.0, "1,450.00"),
        (12450.0, "12,450.00"),
        (145000.0, "1,45,000.00"),
        (1450000.0, "14,50,000.00"),
        (10000000.0, "1,00,00,000.00"),
    ]
    for amt, expected in cases:
        assert gen._format_indian(amt) == expected, f"Failed for {amt}"


def test_generator_rng_isolation():
    """Two generators with the same seed must produce identical output independently."""
    gen_a = IndianSMSGenerator(seed=42)
    gen_b = IndianSMSGenerator(seed=42)
    text_a, entity_a = gen_a.generate_debit_sample()
    text_b, entity_b = gen_b.generate_debit_sample()
    assert text_a == text_b
    assert entity_a.amount == entity_b.amount


def test_generator_different_seeds_differ():
    """Generators with different seeds must produce different output."""
    gen_a = IndianSMSGenerator(seed=1)
    gen_b = IndianSMSGenerator(seed=2)
    texts_a = [gen_a.generate_debit_sample()[0] for _ in range(10)]
    texts_b = [gen_b.generate_debit_sample()[0] for _ in range(10)]
    assert texts_a != texts_b


def test_generator_labeled_fields_exist_in_sms_text():
    """Every extracted label field must match content observable in the generated SMS."""
    gen = IndianSMSGenerator(seed=42)
    header_map = {bank["name"]: bank["headers"] for bank in gen.BANKS}

    for _ in range(500):
        sms_text, entity = gen.generate_single_sample()
        for attr in ("account", "reference_id", "otp"):
            val = getattr(entity, attr)
            if val is not None:
                assert str(val) in sms_text, f"{attr}={val!r} missing from {sms_text!r}"

        if entity.date_time is not None:
            assert all(part in sms_text for part in str(entity.date_time).split()), (
                f"date_time={entity.date_time!r} missing from {sms_text!r}"
            )

        if entity.merchant is not None:
            headers = header_map.get(entity.merchant, [])
            assert entity.merchant in sms_text or any(h in sms_text for h in headers), (
                f"merchant={entity.merchant!r} missing from {sms_text!r}"
            )

    # Full 2000-sample production dataset generation satisfies 2% floor with all 8 classes
    splits = gen.generate_dataset(n_samples=2000, val_split=0.10, test_split=0.10)
    assert len(splits["train"]) == 1600
    assert len(splits["validation"]) == 200
    assert len(splits["test"]) == 200

    all_types = set()
    split_texts = {}
    for split_name, rows in splits.items():
        texts = set()
        for row in rows:
            texts.add(row["messages"][1]["content"].strip().lower())
            all_types.add(SMSEntity.from_raw_text(row["messages"][2]["content"]).type)
        split_texts[split_name] = texts

    assert {"debit", "credit", "refund", "otp", "bill", "info", "spam", "promo"} <= all_types
    assert not (split_texts["train"] & split_texts["validation"])
    assert not (split_texts["train"] & split_texts["test"])
    assert not (split_texts["validation"] & split_texts["test"])


def test_real_sms_ingestion_and_dedup_blending(tmp_path):
    """Verify loading real CSV/JSONL annotations and deduplicated blending with synthetic data."""
    import csv

    from slm_sms.data.dataset import (
        blend_real_and_synthetic_splits,
        load_real_sms_records,
        normalize_sms_for_dedup,
    )

    real_csv = tmp_path / "real_sms.csv"
    real_rows = [
        (
            "HDFC Ac *4821 debited Rs 500 to VPA tea@ybl Ref 412345678901",
            "debit",
            "500",
            "INR",
            "tea@ybl",
            "4821",
            "412345678901",
            "false",
        ),
        (
            "Your UPI txn Rs.999 to zomato@hdfcbank failed Ref 412345678902",
            "info",
            "999",
            "INR",
            "zomato@hdfcbank",
            "",
            "412345678902",
            "false",
        ),
        (
            "Paytm KYC pending! Update via bit.ly/kyc99 to avoid block",
            "spam",
            "",
            "",
            "",
            "",
            "",
            "true",
        ),
        (
            "481920 is your OTP for Rs 1200 spend at Swiggy on Card XX1122",
            "otp",
            "1200",
            "INR",
            "Swiggy",
            "1122",
            "",
            "false",
        ),
        (
            "Refund of Rs 299 credited to Card **1122 from Amazon India",
            "refund",
            "299",
            "INR",
            "Amazon India",
            "1122",
            "",
            "false",
        ),
    ]
    with open(real_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sms_text",
                "type",
                "amount",
                "currency",
                "merchant",
                "account",
                "reference_id",
                "spam",
            ]
        )
        writer.writerows(real_rows)

    real_records = load_real_sms_records(real_csv)
    assert len(real_records) == 5

    # Include a duplicate of real_rows[0] inside synthetic splits to confirm dedup removes leakage
    synth = IndianSMSGenerator(seed=7).generate_dataset(
        n_samples=40, val_split=0.15, test_split=0.10, min_class_fraction=0.0
    )
    synth["train"].append(real_records[0])

    blended = blend_real_and_synthetic_splits(
        real_records=real_records,
        synthetic_splits=synth,
        val_split=0.20,
        test_split=0.20,
        seed=42,
    )
    seen_across = {}
    for split_name, items in blended.items():
        for rec in items:
            key = normalize_sms_for_dedup(rec["messages"][1]["content"])
            assert key not in seen_across, (
                f"Duplicate SMS leaked across {seen_across[key]} and {split_name}"
            )
            seen_across[key] = split_name
