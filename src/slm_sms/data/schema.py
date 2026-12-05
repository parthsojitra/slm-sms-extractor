"""Pydantic schemas for Indian SMS structured entity extraction."""

from __future__ import annotations

import json
import re
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class TransactionType(StrEnum):
    DEBIT = "debit"
    CREDIT = "credit"
    OTP = "otp"
    BILL = "bill"
    REFUND = "refund"
    PROMO = "promo"
    INFO = "info"
    SPAM = "spam"


class SMSEntity(BaseModel):
    """Structured entity extracted from an SMS message."""

    type: Literal["debit", "credit", "otp", "bill", "refund", "promo", "info", "spam"] = Field(
        description="Classification of the SMS message"
    )
    amount: float | None = Field(
        default=None,
        description="Transaction or bill amount in decimal format",
    )
    currency: str | None = Field(
        default="INR",
        description="Currency code (e.g., INR, USD)",
    )
    merchant: str | None = Field(
        default=None,
        description="Merchant, sender, vendor, or UPI handle (e.g., swiggy@axisbank, Amazon)",
    )
    account: str | None = Field(
        default=None,
        description="Last 4 digits or masked identifier of the bank account or card (e.g., 4821)",
    )
    balance: float | None = Field(
        default=None,
        description="Available or net account balance after transaction",
    )
    reference_id: str | None = Field(
        default=None,
        description="Transaction reference ID, UTR number, or order ID",
    )
    date_time: str | None = Field(
        default=None,
        description="Extracted transaction timestamp or date string",
    )
    otp: str | None = Field(
        default=None,
        description="One-time password code (if message contains an OTP)",
    )
    category: str | None = Field(
        default=None,
        description="Broad category (food_dining, shopping, utilities, travel, banking, spam)",
    )
    spam: bool = Field(
        default=False,
        description="Whether the SMS is unsolicited promotional/fraud/spam content",
    )

    @field_validator("type", mode="before")
    @classmethod
    def clean_type(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("currency", mode="before")
    @classmethod
    def clean_currency(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        if not s:
            return None
        lower = s.lower().rstrip(".")
        if lower in ("rs", "inr", "₹", "rupees", "rupee"):
            return "INR"
        return s.upper()

    @field_validator("account", mode="before")
    @classmethod
    def clean_account(cls, v: Any) -> str | None:
        if v is None:
            return None
        s = str(v).strip()
        # Extract trailing digits or masked digits like **4821, ...4821, XX4821, Card 4821 (Axis)
        match = re.search(r"(\d{3,6})\s*$", s)
        if not match:
            matches = re.findall(r"\b(\d{3,6})\b", s)
            if matches:
                return matches[-1]
        if match:
            return match.group(1)
        return s if s else None

    @field_validator("amount", "balance", mode="before")
    @classmethod
    def clean_amount(cls, v: Any) -> float | None:
        if v is None:
            return None
        if isinstance(v, (int, float)):
            return float(v)
        s = re.sub(
            r"(?:rs\.?|inr|usd|eur|gbp|aed|sgd|₹|/-|,|\s)",
            "",
            str(v),
            flags=re.IGNORECASE,
        )
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None

    def to_compact_json(self) -> str:
        """Dump JSON omitting None fields for clean training labels."""
        data = self.model_dump(exclude_none=True)
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)

    @classmethod
    def from_raw_text(cls, text: str) -> SMSEntity:
        """Parse raw model output containing JSON markdown or raw JSON."""
        # Strip any Qwen3.5 <think>...</think> reasoning block before extracting JSON
        clean_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        markdown_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", clean_text)
        if markdown_match:
            clean_text = markdown_match.group(1).strip()

        decoder = json.JSONDecoder()
        try:
            data = json.loads(clean_text)
            if isinstance(data, dict):
                return cls(**data)
        except json.JSONDecodeError:
            pass

        idx = 0
        while True:
            start = clean_text.find("{", idx)
            if start == -1:
                break
            try:
                data, _ = decoder.raw_decode(clean_text, start)
                if isinstance(data, dict):
                    return cls(**data)
            except json.JSONDecodeError:
                pass
            idx = start + 1

        data = json.loads(clean_text)
        return cls(**data)


class SMSChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class SMSChatSample(BaseModel):
    """Hugging Face Chat format sample."""

    messages: list[SMSChatMessage]
