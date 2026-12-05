"""Dataset utilities for saving, loading, validating, deduplicating, and blending Indian SMS data."""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

from slm_sms.core.config import to_relative_path
from slm_sms.data.schema import SMSChatMessage, SMSChatSample, SMSEntity

SYSTEM_PROMPT = "Extract structured JSON from SMS. Output valid JSON only."


def save_jsonl(samples: list[dict[str, Any]], filepath: str | Path) -> Path:
    """Save records to a JSONL file and return a portable workspace-relative path."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples)
    return Path(to_relative_path(path) or str(path))


def load_jsonl(filepath: str | Path) -> list[dict[str, Any]]:
    """Load records from a JSONL file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at {path}")
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def normalize_sms_for_dedup(sms_text: str) -> str:
    """Normalize whitespace and case for cross-split SMS deduplication."""
    return re.sub(r"\s+", " ", sms_text.strip().lower())


def _coerce_entity_value(value: Any) -> Any:
    """Coerce blank CSV string cells to None and boolean strings cleanly."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "" or stripped.lower() in ("none", "null", "nan"):
            return None
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
        return stripped
    return value


def _record_to_chat_sample(
    row: dict[str, Any], system_prompt: str = SYSTEM_PROMPT
) -> dict[str, Any]:
    """Validate and normalize a raw SMS annotation row into HF chat sample format."""
    if "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 3:
        sms_text = str(row["messages"][1]["content"]).strip()
        entity = SMSEntity.from_raw_text(str(row["messages"][2]["content"]))
        return SMSChatSample(
            messages=[
                SMSChatMessage(role="system", content=system_prompt),
                SMSChatMessage(role="user", content=sms_text),
                SMSChatMessage(role="assistant", content=entity.to_compact_json()),
            ]
        ).model_dump()

    sms_raw = row.get("sms_text") or row.get("text") or row.get("sms") or row.get("input")
    if not isinstance(sms_raw, str) or not sms_raw.strip():
        raise ValueError("Row must contain a non-empty 'sms_text'/'text' field or 'messages' list.")

    label_payload = row.get("entity") or row.get("label") or row.get("output")
    if isinstance(label_payload, str):
        entity = SMSEntity.from_raw_text(label_payload)
    elif isinstance(label_payload, dict):
        entity = SMSEntity(**label_payload)
    else:
        entity_fields = (
            "type",
            "amount",
            "currency",
            "merchant",
            "account",
            "balance",
            "reference_id",
            "date_time",
            "otp",
            "category",
            "spam",
        )
        extracted = {
            k: _coerce_entity_value(row[k])
            for k in entity_fields
            if k in row and _coerce_entity_value(row[k]) is not None
        }
        entity = SMSEntity(**extracted)

    return SMSChatSample(
        messages=[
            SMSChatMessage(role="system", content=system_prompt),
            SMSChatMessage(role="user", content=sms_raw.strip()),
            SMSChatMessage(role="assistant", content=entity.to_compact_json()),
        ]
    ).model_dump()


def load_real_sms_records(
    filepath: str | Path,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Load and validate labeled production SMS records from ``.jsonl``, ``.json``, or ``.csv``.

    Accepted row formats:
    - Hugging Face chat format: ``{"messages": [...]}``
    - Nested label JSON/JSONL: ``{"sms_text": "...", "entity": {...}}`` (or ``text`` / ``label``)
    - Flat columns (JSONL/CSV): ``sms_text,type,amount,currency,merchant,account,...``
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Real SMS dataset file not found at {path}")

    suffix = path.suffix.lower()
    raw_rows: list[dict[str, Any]]
    if suffix == ".jsonl":
        raw_rows = load_jsonl(path)
    elif suffix == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list):
            raise ValueError(f"Expected a JSON array of records in {path}")
        raw_rows = loaded
    elif suffix == ".csv":
        with open(path, encoding="utf-8", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
    else:
        raise ValueError(
            f"Unsupported real SMS dataset format {suffix!r}; use .jsonl, .json, or .csv"
        )

    validated: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows, start=1):
        try:
            validated.append(_record_to_chat_sample(row, system_prompt=system_prompt))
        except Exception as exc:
            raise ValueError(f"Invalid SMS annotation at row {idx} of {path}: {exc}") from exc
    return validated


def deduplicate_chat_records(
    records: list[dict[str, Any]],
    seen_texts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Remove records whose normalized SMS text already appeared, preserving order."""
    seen = seen_texts if seen_texts is not None else set()
    unique: list[dict[str, Any]] = []
    for rec in records:
        key = normalize_sms_for_dedup(rec["messages"][1]["content"])
        if key not in seen:
            seen.add(key)
            unique.append(rec)
    return unique


def blend_real_and_synthetic_splits(
    real_records: list[dict[str, Any]],
    synthetic_splits: dict[str, list[dict[str, Any]]],
    val_split: float = 0.10,
    test_split: float = 0.10,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Split validated real SMS across train/val/test and blend cleanly with synthetic splits."""
    rng = random.Random(seed)
    real_pool = deduplicate_chat_records(list(real_records))
    rng.shuffle(real_pool)

    n_real = len(real_pool)
    n_test = int(n_real * test_split)
    if n_real >= 5 and test_split > 0 and n_test == 0:
        n_test = 1
    n_val = int(n_real * val_split)
    if n_real >= 4 and val_split > 0 and n_val == 0:
        n_val = 1

    real_test = real_pool[:n_test]
    real_val = real_pool[n_test : n_test + n_val]
    real_train = real_pool[n_test + n_val :]

    seen: set[str] = {normalize_sms_for_dedup(rec["messages"][1]["content"]) for rec in real_pool}

    synth_train = deduplicate_chat_records(synthetic_splits.get("train", []), seen)
    synth_val = deduplicate_chat_records(synthetic_splits.get("validation", []), seen)
    synth_test = deduplicate_chat_records(synthetic_splits.get("test", []), seen)

    merged_train = real_train + synth_train
    merged_val = real_val + synth_val
    merged_test = real_test + synth_test
    rng.shuffle(merged_train)
    rng.shuffle(merged_val)
    rng.shuffle(merged_test)

    return {
        "train": merged_train,
        "validation": merged_val,
        "test": merged_test,
    }


def build_hf_dataset(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]] | None = None,
    test_records: list[dict[str, Any]] | None = None,
) -> DatasetDict:
    """Convert raw message dicts into a Hugging Face DatasetDict."""
    dataset_dict = {"train": Dataset.from_list(train_records)}
    if val_records:
        dataset_dict["validation"] = Dataset.from_list(val_records)
    if test_records:
        dataset_dict["test"] = Dataset.from_list(test_records)
    return DatasetDict(dataset_dict)


def load_hf_dataset_from_dir(data_dir: str | Path) -> DatasetDict:
    """Load train.jsonl, val.jsonl, test.jsonl from directory into Hugging Face DatasetDict."""
    d = Path(data_dir)
    train_path = d / "train.jsonl"
    val_path = d / "val.jsonl"
    test_path = d / "test.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing train.jsonl at {train_path}")

    train_data = load_jsonl(train_path)
    val_data = load_jsonl(val_path) if val_path.exists() else None
    test_data = load_jsonl(test_path) if test_path.exists() else None

    return build_hf_dataset(train_data, val_data, test_data)
