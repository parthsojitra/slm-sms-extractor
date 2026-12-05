"""Unit tests for the training pipeline and SFTTrainer integration."""

import pytest
from datasets import Dataset, DatasetDict
from torch import nn
from transformers import (
    GenerationConfig,
    PretrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerFast,
)
from trl import SFTConfig, SFTTrainer

from slm_sms.training.trainer import SMSTrainingPipeline


class DummyConfig(PretrainedConfig):
    model_type = "dummy"
    vocab_size = 200
    hidden_size = 16


class DummyBackbone(nn.Module):
    def __init__(self, vocab_size: int = 200, hidden_size: int = 16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids=None, **kwargs):
        from transformers.modeling_outputs import BaseModelOutputWithPast

        return BaseModelOutputWithPast(last_hidden_state=self.proj(self.embed(input_ids)))


class DummyModel(PreTrainedModel):
    config_class = DummyConfig
    base_model_prefix = "model"

    def __init__(self, config):
        super().__init__(config)
        self.model = DummyBackbone(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.generation_config = GenerationConfig()

    def get_output_embeddings(self):
        return self.lm_head

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids}

    def forward(self, input_ids=None, labels=None, **kwargs):
        from transformers.modeling_outputs import CausalLMOutputWithPast

        outputs = self.model(input_ids=input_ids, **kwargs)
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, self.config.vocab_size),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)


@pytest.fixture
def dummy_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    tok = Tokenizer(
        WordLevel(
            {
                "<unk>": 0,
                "<pad>": 1,
                "<eos>": 2,
                "<|im_start|>": 3,
                "<|im_end|>": 4,
                "user": 5,
                "assistant": 6,
                "system": 7,
                "hi": 8,
            },
            unk_token="<unk>",
        )
    )
    tok.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok)
    tokenizer.pad_token = "<pad>"
    tokenizer.eos_token = "<eos>"
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ '<|im_start|> ' + message['role'] + ' ' + message['content'] + ' <|im_end|> ' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|> assistant ' }}{% endif %}"
    )
    return tokenizer


def test_training_pipeline_setup(tmp_path, dummy_tokenizer):
    pipeline = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=tmp_path / "lora_out",
    )

    # Inject mock model and tokenizer to test configuration without downloading weights
    pipeline.model = DummyModel(DummyConfig())
    pipeline.tokenizer = dummy_tokenizer

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "Extract JSON"},
                            {"role": "user", "content": "Rs 100 debited from A/c 1234"},
                            {"role": "assistant", "content": '{"amount":100.0}'},
                        ]
                    }
                ]
            ),
            "validation": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "Extract JSON"},
                            {"role": "user", "content": "Rs 200 debited from A/c 5678"},
                            {"role": "assistant", "content": '{"amount":200.0}'},
                        ]
                    }
                ]
            ),
        }
    )

    # Verify SFTTrainer creation via train method parameters logic
    from slm_sms.models.model_loader import get_device_and_dtype

    _, _, dev_name = get_device_and_dtype()
    use_cpu = dev_name == "cpu"

    sft_config = SFTConfig(
        output_dir=str(tmp_path / "lora_out"),
        max_length=64,
        use_cpu=use_cpu,
        fp16=False,
        bf16=False,
        num_train_epochs=1,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=pipeline.model,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=pipeline.tokenizer,
        args=sft_config,
    )

    assert trainer is not None
    assert trainer.train_dataset is not None
    assert trainer.eval_dataset is not None


def test_training_pipeline_train_smoke(tmp_path, dummy_tokenizer):
    """Execute pipeline.train() end-to-end with a tiny dummy model to catch SFTConfig/TRL kwargs drift."""
    pipeline = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=tmp_path / "lora_smoke",
    )
    pipeline.model = DummyModel(DummyConfig())
    pipeline.tokenizer = dummy_tokenizer

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            ),
            "validation": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            ),
        }
    )

    metrics = pipeline.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        max_length=64,
        warmup_ratio=0.05,
        logging_steps=1,
        eval_steps=1,
    )
    assert "train_loss" in metrics
    assert "eval_loss" in metrics
    assert metrics["run_id"]
    run_dir = tmp_path / "lora_smoke" / "runs" / metrics["run_id"]
    latest_link = tmp_path / "lora_smoke" / "latest"
    assert run_dir.exists()
    assert (run_dir / "run_metadata.json").exists()
    assert latest_link.is_symlink()
    assert latest_link.resolve() == run_dir.resolve()


def test_versioned_runs_preserve_history_and_update_latest(tmp_path, dummy_tokenizer):
    """Running multiple trainings preserves older runs, avoids collisions, and promotes `latest`."""
    import json

    from slm_sms.models.model_loader import resolve_adapter_path

    base_out = tmp_path / "versioned_out"
    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            )
        }
    )

    # First run with custom run_name="exp" and change description
    p1 = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=base_out,
        run_name="exp",
        description="Initial baseline with 800 samples",
    )
    p1.model = DummyModel(DummyConfig())
    p1.tokenizer = dummy_tokenizer
    m1 = p1.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    (p1.output_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    # Second run with the same run_name="exp" must auto-suffix to "exp_1" without overwriting "exp"
    p2 = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=base_out,
        run_name="exp",
        description="Increased dataset to 2500 samples + lakh formatting",
    )
    p2.model = DummyModel(DummyConfig())
    p2.tokenizer = dummy_tokenizer
    m2 = p2.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    (p2.output_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    assert m1["run_id"] == "exp"
    assert m1["description"] == "Initial baseline with 800 samples"
    assert m2["run_id"] == "exp_1"
    assert m2["description"] == "Increased dataset to 2500 samples + lakh formatting"
    assert (base_out / "runs" / "exp" / "run_metadata.json").exists()
    assert (base_out / "runs" / "exp_1" / "run_metadata.json").exists()

    latest_link = base_out / "latest"
    assert latest_link.is_symlink()
    assert latest_link.resolve() == p2.output_dir.resolve()
    assert resolve_adapter_path(base_out) == str(p2.output_dir.resolve())

    meta2 = json.loads((p2.output_dir / "run_metadata.json").read_text())
    assert meta2["run_id"] == "exp_1"
    assert meta2["versioned"] is True
    assert meta2["description"] == "Increased dataset to 2500 samples + lakh formatting"
    assert meta2["dataset"]["train_samples"] == 1
    assert meta2["lora"]["r"] == 16
    assert meta2["training_params"]["num_train_epochs"] == 1

    from slm_sms.training import list_training_runs

    listed = list_training_runs(base_out)
    assert [r["run_id"] for r in listed] == ["exp_1", "exp"]
    assert listed[0]["is_latest"] is True
    assert listed[1]["is_latest"] is False


def test_unversioned_run_writes_directly_to_output_dir(tmp_path, dummy_tokenizer):
    """versioned=False disables runs/<timestamp>/ and latest symlink creation."""
    out = tmp_path / "flat_out"
    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            )
        }
    )
    p = SMSTrainingPipeline(model_id="Qwen/Qwen3.5-2B", output_dir=out, versioned=False)
    p.model = DummyModel(DummyConfig())
    p.tokenizer = dummy_tokenizer
    metrics = p.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    assert metrics["output_dir"] == str(out)
    assert (out / "run_metadata.json").exists()
    assert not (out / "runs").exists()
    assert not (out / "latest").exists()


def test_warm_start_from_existing_peft_adapter(tmp_path, dummy_tokenizer):
    """Verify setup_peft_model + SMSTrainingPipeline warm-start from a saved LoRA adapter."""
    import json

    from slm_sms.models.model_loader import get_lora_config, setup_peft_model

    # Build a real PEFT LoRA adapter on DummyModel (targeting DummyBackbone's `proj` Linear layer)
    base_model_v1 = DummyModel(DummyConfig())
    lora_cfg = get_lora_config(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["proj"])
    peft_v1 = setup_peft_model(base_model_v1, lora_config=lora_cfg)

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            )
        }
    )

    out_root = tmp_path / "lora_versions"
    p1 = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=out_root,
        run_name="v1",
        description="Initial v1 LoRA",
    )
    p1.model = peft_v1
    p1.tokenizer = dummy_tokenizer
    p1.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    assert (p1.output_dir / "adapter_config.json").exists()

    # Warm-start v2 using base_out ("latest") via setup_peft_model(..., adapter_path=...)
    p2 = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=out_root,
        run_name="v2",
        description="Warm-started from v1",
        init_adapter_path=out_root,  # resolves through `latest` -> runs/v1
    )
    assert p2.init_adapter_path == str(p1.output_dir.resolve())

    base_model_v2 = DummyModel(DummyConfig())
    p2.model = setup_peft_model(base_model_v2, adapter_path=p2.init_adapter_path)
    p2.tokenizer = dummy_tokenizer

    # Ensure loaded LoRA weights are actually trainable (is_trainable=True)
    trainable_params, _ = p2.model.get_nb_trainable_parameters()
    assert trainable_params > 0

    m2 = p2.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    assert m2["init_adapter_path"] == str(p1.output_dir.resolve())

    meta2 = json.loads((p2.output_dir / "run_metadata.json").read_text())
    assert meta2["lineage"]["init_adapter_path"] == str(p1.output_dir.resolve())
    assert (out_root / "latest").resolve() == p2.output_dir.resolve()


def test_resume_from_checkpoint_restores_step_and_records_lineage(tmp_path, dummy_tokenizer):
    """Verify resume_from_checkpoint continues from a saved checkpoint-* and records lineage."""
    import json

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    },
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    },
                ]
            )
        }
    )

    out_root = tmp_path / "resume_versions"
    p1 = SMSTrainingPipeline(model_id="Qwen/Qwen3.5-2B", output_dir=out_root, run_name="r1")
    p1.model = DummyModel(DummyConfig())
    p1.tokenizer = dummy_tokenizer
    p1.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        eval_steps=None,
        logging_steps=1,
    )
    ckpts = list(p1.output_dir.glob("checkpoint-*"))
    assert len(ckpts) == 1

    # Resume from r1's checkpoint for epoch 2 into a new versioned run r2
    p2 = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=out_root,
        run_name="r2",
        description="Resumed from r1 for epoch 2",
    )
    p2.model = DummyModel(DummyConfig())
    p2.tokenizer = dummy_tokenizer
    m2 = p2.train(
        dataset=ds,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        eval_steps=None,
        logging_steps=1,
        resume_from_checkpoint=p1.output_dir,  # passes run dir -> auto-picks checkpoint-*
    )
    assert m2["resume_from_checkpoint"] == str(ckpts[0].resolve())
    meta2 = json.loads((p2.output_dir / "run_metadata.json").read_text())
    assert meta2["lineage"]["resume_from_checkpoint"] == str(ckpts[0].resolve())


def test_missing_init_or_resume_checkpoint_raises(tmp_path):
    """Fail fast with FileNotFoundError if adapter or checkpoint does not exist."""
    missing = tmp_path / "nonexistent"
    with pytest.raises(FileNotFoundError, match="Initial adapter checkpoint not found"):
        SMSTrainingPipeline(output_dir=tmp_path / "out", init_adapter_path=missing)

    p = SMSTrainingPipeline(output_dir=tmp_path / "out2")
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        p._resolve_resume_checkpoint(missing)


def test_resolve_tuning_mode_and_config_precedence():
    """Verify CLI flags > YAML config > Settings precedence for LoRA vs QLoRA."""
    from slm_sms.models.model_loader import (
        resolve_quantization_settings_from_config,
        resolve_tuning_mode,
    )

    assert resolve_tuning_mode() == ("lora", False, False)
    assert resolve_tuning_mode("qlora") == ("qlora", True, False)
    assert resolve_tuning_mode("qlora", qlora_bits=8) == ("qlora", False, True)
    assert resolve_tuning_mode(use_4bit=True) == ("qlora", True, False)
    assert resolve_tuning_mode(use_8bit=True) == ("qlora", False, True)
    # Changing only YAML tuning_mode='qlora' while stale use_4bit=False stays in YAML works cleanly
    assert resolve_tuning_mode("qlora", use_4bit=False, use_8bit=False) == ("qlora", True, False)

    with pytest.raises(ValueError, match="Conflicting settings"):
        resolve_tuning_mode("lora", use_4bit=True)
    with pytest.raises(ValueError, match="Unsupported tuning_mode"):
        resolve_tuning_mode("full_ft")

    yaml_lora = {"model": {"tuning_mode": "lora", "use_4bit": False, "use_8bit": False}}
    yaml_qlora = {
        "model": {"tuning_mode": "qlora", "use_4bit": True, "use_8bit": False},
        "qlora": {"bits": 4, "quant_type": "nf4", "double_quant": True, "compute_dtype": "float16"},
    }

    # CLI --4bit or --mode qlora overrides YAML tuning_mode='lora' & use_4bit=False
    s1 = resolve_quantization_settings_from_config(yaml_lora, cli_use_4bit=True)
    assert s1["tuning_mode"] == "qlora"
    assert s1["use_4bit"] is True

    s2 = resolve_quantization_settings_from_config(
        yaml_lora, cli_tuning_mode="qlora", cli_quant_type="fp4", cli_double_quant=False
    )
    assert s2["tuning_mode"] == "qlora"
    assert s2["use_4bit"] is True
    assert s2["bnb_4bit_quant_type"] == "fp4"
    assert s2["bnb_4bit_use_double_quant"] is False

    # CLI --mode lora or --no-4bit overrides YAML tuning_mode='qlora' cleanly
    s3 = resolve_quantization_settings_from_config(yaml_qlora, cli_tuning_mode="lora")
    assert s3["tuning_mode"] == "lora"
    assert s3["use_4bit"] is False
    assert s3["use_8bit"] is False

    s4 = resolve_quantization_settings_from_config(yaml_qlora, cli_use_4bit=False)
    assert s4["tuning_mode"] == "lora"
    assert s4["use_4bit"] is False


def test_qlora_fails_fast_when_bitsandbytes_missing_or_unsupported(tmp_path, monkeypatch):
    """Fail fast with actionable instructions before downloading weights when QLoRA cannot run."""
    import importlib
    import sys
    import types

    import torch

    from slm_sms.models import model_loader

    monkeypatch.setattr(
        model_loader,
        "get_device_and_dtype",
        lambda: (torch.device("cpu"), torch.float16, "mps"),
    )

    real_import = importlib.import_module

    def missing_bnb(name, *args, **kwargs):
        if name == "bitsandbytes":
            raise ImportError("No module named 'bitsandbytes'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", missing_bnb)
    monkeypatch.setattr(
        model_loader.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **kw: pytest.fail("Should not attempt weight download when bnb is missing"),
    )

    with pytest.raises(ImportError, match="bitsandbytes"):
        model_loader.load_model("Qwen/Qwen3.5-2B", use_4bit=True)

    p = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=tmp_path / "qlora_fail_fast",
        tuning_mode="qlora",
    )
    with pytest.raises(ImportError, match="tuning_mode='lora'"):
        p.initialize_model_and_tokenizer()

    # Now simulate an older bitsandbytes build that supports only CUDA while device is MPS
    monkeypatch.setattr(importlib, "import_module", real_import)
    fake_bnb = types.SimpleNamespace(__version__="0.43.0", supported_torch_devices={"cuda"})
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake_bnb)

    with pytest.raises(RuntimeError, match="only supports \\['cuda'\\]"):
        model_loader.load_model("Qwen/Qwen3.5-2B", use_4bit=True)


def test_qlora_loads_bitsandbytes_config_on_mps_and_cuda(monkeypatch):
    """Verify QLoRA passes configured BitsAndBytesConfig on both MPS and CUDA when bnb supports it."""
    import sys
    import types

    import torch

    from slm_sms.models import model_loader

    fake_bnb = types.SimpleNamespace(__version__="0.46.0", supported_torch_devices={"cuda", "mps"})
    monkeypatch.setitem(sys.modules, "bitsandbytes", fake_bnb)

    captured: dict = {}

    def fake_from_pretrained(model_id, **kwargs):
        captured["model_id"] = model_id
        captured["kwargs"] = kwargs
        return DummyModel(DummyConfig())

    monkeypatch.setattr(model_loader.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    monkeypatch.setattr(
        model_loader,
        "get_device_and_dtype",
        lambda: (torch.device("cpu"), torch.float16, "mps"),
    )

    model_loader.load_model(
        "Qwen/Qwen3.5-2B",
        use_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype="auto",
    )
    qcfg = captured["kwargs"]["quantization_config"]
    assert qcfg.load_in_4bit is True
    assert qcfg.bnb_4bit_quant_type == "nf4"
    assert qcfg.bnb_4bit_use_double_quant is True
    assert qcfg.bnb_4bit_compute_dtype == torch.float16
    assert captured["kwargs"]["device_map"] == "mps"


def test_pipeline_records_qlora_metadata_and_cli_flags(tmp_path, dummy_tokenizer, monkeypatch):
    """Verify SMSTrainingPipeline metadata & CLI train flags cleanly switch between LoRA and QLoRA."""
    import json

    from typer.testing import CliRunner

    from slm_sms.cli import app

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            )
        }
    )

    out_root = tmp_path / "qlora_meta"
    p = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-2B",
        output_dir=out_root,
        tuning_mode="qlora",
        bnb_4bit_quant_type="fp4",
        bnb_4bit_use_double_quant=False,
        bnb_4bit_compute_dtype="float16",
        run_name="q1",
    )
    p.model = DummyModel(DummyConfig())
    p.tokenizer = dummy_tokenizer
    metrics = p.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    assert metrics["tuning_mode"] == "qlora"
    meta = json.loads((p.output_dir / "run_metadata.json").read_text())
    assert meta["tuning_mode"] == "qlora"
    assert meta["lora"]["tuning_mode"] == "qlora"
    assert meta["lora"]["use_4bit"] is True
    assert meta["lora"]["use_8bit"] is False
    assert meta["lora"]["quant_type"] == "fp4"
    assert meta["lora"]["double_quant"] is False
    assert meta["lora"]["compute_dtype"] == "float16"

    # Verify CLI `--mode qlora` overrides config/train_config.yaml `tuning_mode: "lora"`
    seen: dict = {}

    class StubPipeline:
        def __init__(self, **kwargs):
            seen["init"] = kwargs

        def train(self, **kwargs):
            seen["train"] = kwargs
            return {"train_loss": 0.1, "tuning_mode": seen["init"]["tuning_mode"]}

    import slm_sms.data.dataset as ds_mod
    import slm_sms.training.trainer as trainer_mod

    monkeypatch.setattr(ds_mod, "load_hf_dataset_from_dir", lambda _d: ds)
    monkeypatch.setattr(trainer_mod, "SMSTrainingPipeline", StubPipeline)

    runner = CliRunner()
    # CLI `--mode lora` overrides YAML default `tuning_mode: "qlora"` and forwards `lora.target_modules`
    res_lora = runner.invoke(
        app,
        [
            "train",
            "--config",
            "config/train_config.yaml",
            "--mode",
            "lora",
        ],
    )
    assert res_lora.exit_code == 0, res_lora.output
    assert seen["init"]["model_id"] == "Qwen/Qwen3.5-4B"
    assert seen["init"]["tuning_mode"] == "lora"
    assert seen["init"]["use_4bit"] is False
    assert seen["init"]["lora_target_modules"] == "all-linear"

    res = runner.invoke(
        app,
        [
            "train",
            "--config",
            "config/train_config.yaml",
            "--model-id",
            "Qwen/Qwen2.5-7B-Instruct",
            "--mode",
            "qlora",
            "--quant-type",
            "fp4",
            "--no-double-quant",
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen["init"]["model_id"] == "Qwen/Qwen2.5-7B-Instruct"
    assert seen["init"]["tuning_mode"] == "qlora"
    assert seen["init"]["use_4bit"] is True
    assert seen["init"]["bnb_4bit_quant_type"] == "fp4"
    assert seen["init"]["bnb_4bit_use_double_quant"] is False

    # Verify scripts/train.py also honors --model_id and forwards lora.target_modules
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("train_script", "scripts/train.py")
    assert spec and spec.loader
    train_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_script)
    monkeypatch.setattr(train_script, "load_hf_dataset_from_dir", lambda _d: ds)
    monkeypatch.setattr(train_script, "SMSTrainingPipeline", StubPipeline)
    seen.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/train.py",
            "--config",
            "config/train_config.yaml",
            "--model_id",
            "Qwen/Qwen3.5-4B",
            "--tuning_mode",
            "qlora",
        ],
    )
    train_script.main()
    assert seen["init"]["model_id"] == "Qwen/Qwen3.5-4B"
    assert seen["init"]["tuning_mode"] == "qlora"
    assert seen["init"]["lora_target_modules"] == "all-linear"

    # And `slm-sms runs` renders the Mode column cleanly
    runs_res = runner.invoke(app, ["runs", "--output-dir", str(out_root)])
    assert runs_res.exit_code == 0
    assert "qlora-4bit" in runs_res.output


def test_qwen35_hybrid_all_linear_lora_and_metadata(tmp_path, dummy_tokenizer):
    """Verify Qwen3.5 hybrid attention + GatedDeltaNet layers receive LoRA with 'all-linear'."""
    import json

    from transformers import AutoModelForCausalLM, Qwen3_5TextConfig

    from slm_sms.models.model_loader import get_lora_config, setup_peft_model

    tiny_cfg = Qwen3_5TextConfig(
        vocab_size=200,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    base_model = AutoModelForCausalLM.from_config(tiny_cfg)
    lora_cfg = get_lora_config(r=4, lora_alpha=8, lora_dropout=0.0)
    assert lora_cfg.target_modules == "all-linear"

    peft_model = setup_peft_model(base_model, lora_config=lora_cfg)
    adapted_modules = {
        name.split(".lora_")[0].rsplit(".", 1)[-1]
        for name, _ in peft_model.named_parameters()
        if "lora_" in name
    }
    assert {"q_proj", "v_proj", "in_proj_qkv", "out_proj", "gate_proj", "down_proj"}.issubset(
        adapted_modules
    )

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "hi"},
                            {"role": "user", "content": "hi user"},
                            {"role": "assistant", "content": "hi assistant hi"},
                        ]
                    }
                ]
            )
        }
    )
    p = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-4B",
        output_dir=tmp_path / "qwen35_hybrid",
        lora_r=4,
        lora_alpha=8,
        lora_target_modules="all-linear",
        tuning_mode="qlora",
        run_name="q35",
    )
    p.model = peft_model
    p.tokenizer = dummy_tokenizer
    p.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
    )
    meta = json.loads((p.output_dir / "run_metadata.json").read_text())
    assert meta["model_id"] == "Qwen/Qwen3.5-4B"
    assert meta["lora"]["target_modules"] == "all-linear"


def test_completion_only_loss_masks_prompt_and_defaults_to_qwen_sms_qlora(tmp_path):
    """Verify default output_dir rename and prompt-token masking under completion_only_loss."""
    import json
    from pathlib import Path

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    tok_obj = Tokenizer(
        WordLevel(
            {
                "<unk>": 0,
                "<pad>": 1,
                "<eos>": 2,
                "<|im_start|>": 3,
                "<|im_end|>": 4,
                "system": 5,
                "user": 6,
                "assistant": 7,
                "sysprompt": 8,
                "smsinput": 9,
                "jsonanswer": 10,
            },
            unk_token="<unk>",
        )
    )
    tok_obj.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok_obj)
    tokenizer.pad_token = "<pad>"
    tokenizer.eos_token = "<eos>"
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ '<|im_start|> ' + message['role'] + ' ' + message['content'] + ' <|im_end|> ' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|> assistant ' }}{% endif %}"
    )

    default_pipeline = SMSTrainingPipeline()
    assert default_pipeline.base_output_dir == Path("./output/qwen-sms-qlora")

    ds = DatasetDict(
        {
            "train": Dataset.from_list(
                [
                    {
                        "messages": [
                            {"role": "system", "content": "sysprompt"},
                            {"role": "user", "content": "smsinput"},
                            {"role": "assistant", "content": "jsonanswer"},
                        ]
                    }
                ]
            )
        }
    )

    comp_ds = SMSTrainingPipeline._to_completion_only_dataset(ds["train"], tokenizer)
    assert set(comp_ds.column_names) == {"prompt", "completion"}
    assert comp_ds[0]["prompt"].endswith("<|im_start|> assistant ")
    assert comp_ds[0]["completion"] == "jsonanswer"

    trainer = SFTTrainer(
        model=DummyModel(DummyConfig()),
        args=SFTConfig(
            output_dir=str(tmp_path / "mask_check"),
            per_device_train_batch_size=1,
            max_steps=1,
            use_cpu=True,
            bf16=False,
            fp16=False,
            completion_only_loss=True,
            report_to="none",
        ),
        train_dataset=comp_ds,
        processing_class=tokenizer,
    )
    row = trainer.train_dataset[0]
    prompt_len = len(tokenizer(comp_ds[0]["prompt"], add_special_tokens=False)["input_ids"])
    assert prompt_len > 0
    assert all(lbl == -100 for lbl in row["labels"][:prompt_len])
    assert any(lbl != -100 for lbl in row["labels"][prompt_len:])

    pipeline = SMSTrainingPipeline(
        model_id="Qwen/Qwen3.5-4B",
        output_dir=tmp_path / "qwen_qlora_out",
        run_name="comp_mask",
        versioned=True,
    )
    pipeline.model = DummyModel(DummyConfig())
    pipeline.tokenizer = tokenizer
    pipeline.train(
        dataset=ds,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        eval_steps=None,
        logging_steps=1,
        completion_only_loss=True,
    )
    meta = json.loads((pipeline.output_dir / "run_metadata.json").read_text())
    assert meta["training_params"]["completion_only_loss"] is True
    assert (tmp_path / "qwen_qlora_out" / "latest").is_symlink()

    pipeline.release()
    assert pipeline.model is None
    assert pipeline.tokenizer is None


def test_sanitize_run_output_paths_removes_workspace_prefixes(tmp_path, monkeypatch):
    """Ensure run_metadata.json and trainer_state.json never store local host prefixes."""
    import json

    import slm_sms.core.config as cfg_mod
    from slm_sms.training.trainer import list_training_runs, sanitize_run_output_paths

    fake_root = tmp_path / "repo"
    run_dir = fake_root / "output" / "qwen-sms-qlora" / "runs" / "20261205_000001"
    ckpt_dir = run_dir / "checkpoint-50"
    ckpt_dir.mkdir(parents=True)

    monkeypatch.setattr(cfg_mod, "PROJECT_ROOT", fake_root.resolve())

    (run_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "run_id": "20261205_000001",
                "output_dir": str(run_dir.resolve()),
                "lineage": {"init_adapter_path": str(fake_root.resolve() / "output" / "base")},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "trainer_state.json").write_text(
        json.dumps({"best_model_checkpoint": str(ckpt_dir.resolve())}),
        encoding="utf-8",
    )
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps({"best_model_checkpoint": str(ckpt_dir.resolve())}),
        encoding="utf-8",
    )

    changed = sanitize_run_output_paths(run_dir)
    assert changed == 3

    meta = json.loads((run_dir / "run_metadata.json").read_text())
    assert meta["output_dir"] == "output/qwen-sms-qlora/runs/20261205_000001"
    assert meta["lineage"]["init_adapter_path"] == "output/base"

    state = json.loads((run_dir / "trainer_state.json").read_text())
    assert (
        state["best_model_checkpoint"] == "output/qwen-sms-qlora/runs/20261205_000001/checkpoint-50"
    )

    ckpt_state = json.loads((ckpt_dir / "trainer_state.json").read_text())
    assert (
        ckpt_state["best_model_checkpoint"]
        == "output/qwen-sms-qlora/runs/20261205_000001/checkpoint-50"
    )

    listed = list_training_runs(fake_root / "output" / "qwen-sms-qlora")
    assert listed[0]["output_dir"] == "output/qwen-sms-qlora/runs/20261205_000001"
