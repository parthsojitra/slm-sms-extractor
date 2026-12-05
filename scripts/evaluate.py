#!/usr/bin/env python3
"""Script to evaluate and benchmark model extraction accuracy."""

import argparse
import json

from slm_sms.core.config import settings, to_relative_path
from slm_sms.data.dataset import load_jsonl
from slm_sms.inference.engine import SMSExtractorEngine
from slm_sms.training.metrics import compute_extraction_metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on SMS test set")
    parser.add_argument(
        "--test_file", type=str, default="./data/test.jsonl", help="Test JSONL file"
    )
    parser.add_argument("--model_id", type=str, default=settings.model_id, help="Model ID")
    parser.add_argument("--adapter_path", type=str, default=None, help="LoRA adapter directory")
    parser.add_argument("--max_samples", type=int, default=100, help="Max test samples to evaluate")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Micro-batch size for evaluation inference (default: 2 on MPS, 8 on CUDA/CPU)",
    )
    args = parser.parse_args()

    rel_test = to_relative_path(args.test_file) or args.test_file
    rel_adapter = to_relative_path(args.adapter_path) if args.adapter_path else None
    print(f"Loading test records from {rel_test} (max {args.max_samples})...")
    records = load_jsonl(args.test_file)[: args.max_samples]

    print(f"Loading engine with model='{args.model_id}', adapter='{rel_adapter}'...")
    engine = SMSExtractorEngine(model_id_or_path=args.model_id, adapter_path=args.adapter_path)

    predictions = []
    ground_truths = [json.loads(rec["messages"][2]["content"]) for rec in records]
    fallback_count = 0

    eff_batch = args.batch_size or engine.default_batch_size
    print(f"Running evaluation (batch_size={eff_batch})...")
    texts = [rec["messages"][1]["content"] for rec in records]
    results = engine.extract_batch(texts, batch_size=args.batch_size)
    for res in results:
        predictions.append(json.dumps(res["entity"]))
        if res.get("fallback_used"):
            fallback_count += 1
    print(f"  Processed {len(records)}/{len(records)} samples...")

    report = compute_extraction_metrics(predictions, ground_truths)
    print("\n" + "=" * 50)
    print("EXTRACTION BENCHMARK RESULTS")
    print("=" * 50)
    for k, v in report.to_dict().items():
        print(f"  {k:22s}: {v}")
    print(f"  {'regex_fallbacks':22s}: {fallback_count}")
    if report.per_type_accuracy:
        print("  per_type_accuracy     :", report.per_type_accuracy)
    print("=" * 50)


if __name__ == "__main__":
    main()
