#!/usr/bin/env python3
"""Script to generate synthetic Indian SMS data and optionally blend real production SMS."""

import argparse
from pathlib import Path

from slm_sms.core.config import load_yaml_config
from slm_sms.data.dataset import (
    blend_real_and_synthetic_splits,
    load_real_sms_records,
    save_jsonl,
)
from slm_sms.data.generator import IndianSMSGenerator


def main():
    parser = argparse.ArgumentParser(description="Generate and prepare Indian SMS dataset")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config (config/generation_config.yaml)",
    )
    parser.add_argument("--samples", "-n", type=int, default=2000, help="Total synthetic samples")
    parser.add_argument("--output_dir", "-o", type=str, default="./data", help="Output directory")
    parser.add_argument("--val_split", type=float, default=0.10, help="Validation split ratio")
    parser.add_argument("--test_split", type=float, default=0.10, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--real_data_path",
        type=str,
        default=None,
        help="Optional path to labeled real SMS (.jsonl/.json/.csv) to blend with splits",
    )
    parser.add_argument(
        "--no_holdout_templates",
        action="store_true",
        help="Disable template-disjoint holdout between train and validation/test splits",
    )
    args = parser.parse_args()

    distribution = None
    holdout_templates = not args.no_holdout_templates
    real_data_path = args.real_data_path

    if args.config:
        raw_cfg = load_yaml_config(args.config)
        ds_cfg = raw_cfg.get("dataset", {})
        distribution = raw_cfg.get("distribution") or None
        args.samples = int(ds_cfg.get("samples", args.samples))
        args.output_dir = str(ds_cfg.get("output_dir", args.output_dir))
        args.val_split = float(ds_cfg.get("val_split", args.val_split))
        args.test_split = float(ds_cfg.get("test_split", args.test_split))
        args.seed = int(ds_cfg.get("seed", args.seed))
        if not args.no_holdout_templates:
            holdout_templates = bool(ds_cfg.get("holdout_eval_templates", holdout_templates))
        if real_data_path is None:
            real_data_path = ds_cfg.get("real_data_path")

    out_path = Path(args.output_dir)
    print(f"Generating {args.samples} Indian SMS samples into {out_path}...")
    generator = IndianSMSGenerator(seed=args.seed, distribution=distribution)
    splits = generator.generate_dataset(
        n_samples=args.samples,
        val_split=args.val_split,
        test_split=args.test_split,
        holdout_eval_templates=holdout_templates,
    )

    if real_data_path:
        real_records = load_real_sms_records(real_data_path)
        print(f"Blending {len(real_records)} validated real SMS records from {real_data_path}...")
        splits = blend_real_and_synthetic_splits(
            real_records=real_records,
            synthetic_splits=splits,
            val_split=args.val_split,
            test_split=args.test_split,
            seed=args.seed,
        )

    train_file = save_jsonl(splits["train"], out_path / "train.jsonl")
    val_file = save_jsonl(splits["validation"], out_path / "val.jsonl")
    test_file = save_jsonl(splits["test"], out_path / "test.jsonl")

    print("Successfully generated:")
    print(f"  - Train:      {len(splits['train'])} samples -> {train_file}")
    print(f"  - Validation: {len(splits['validation'])} samples -> {val_file}")
    print(f"  - Test:       {len(splits['test'])} samples -> {test_file}")


if __name__ == "__main__":
    main()
