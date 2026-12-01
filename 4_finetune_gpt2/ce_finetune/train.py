"""Causal-LM finetuning for GPT-2 on a list of sentences.

Wraps `transformers.Trainer` with sensible defaults for a small psycholinguistic
fine-tuning study:
    - per-sentence (one-sentence-per-line) corpus
    - 90/10 random train/val split (configurable)
    - early stopping on val loss
    - eval + checkpointing each epoch
    - device auto-detection (CUDA / MPS / CPU)
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
try:
    from transformers.utils.notebook import NotebookProgressCallback
except ImportError:  # pragma: no cover - depends on transformers version
    NotebookProgressCallback = None


@dataclass
class FinetuneConfig:
    model_name: str = "gpt2"
    output_dir: str = "runs/gpt2-attempt1"
    train_sentences: Sequence[str] | None = None
    val_sentences: Sequence[str] | None = None
    val_split: float = 0.1
    
    epochs: int = 10
    batch_size: int = 20
    grad_accum: int = 1
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_length: int = 80   # center-embedded sentences are short
    
    seed: int = 0
    early_stopping_patience: int = 5
    
    save_total_limit: int = 5
    logging_steps: int = 40
    eval_steps: int = 40
    save_steps: int = 40
    fp16: bool | None = None    # None → auto (True on CUDA, False otherwise)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split(sentences: Sequence[str], val_frac: float, seed: int) -> tuple[list[str], list[str]]:
    #rng = random.Random(seed)
    sents = list(sentences)
    #rng.shuffle(sents)  # the training sentences will have their designated order.
    n_val = max(1, int(len(sents) * val_frac))
    return sents[n_val:], sents[:n_val]


def _build_dataset(sentences: Sequence[str], tokenizer, max_length: int) -> Dataset:
    ds = Dataset.from_dict({"text": list(sentences)})

    def tokenize(batch):
        out = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        return out

    return ds.map(tokenize, batched=True, remove_columns=["text"])


def finetune(cfg: FinetuneConfig) -> dict:
    """Run finetuning. Returns a dict with metrics and the trained model dir."""
    _seed_everything(cfg.seed)

    if not cfg.train_sentences:
        raise ValueError("train_sentences is empty")

    if cfg.val_sentences is None:
        train_sents, val_sents = _split(cfg.train_sentences, cfg.val_split, cfg.seed)
    else:
        train_sents, val_sents = list(cfg.train_sentences), list(cfg.val_sentences)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # GPT-2 has no pad by default

    model = AutoModelForCausalLM.from_pretrained(cfg.model_name)
    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id

    train_ds = _build_dataset(train_sents, tokenizer, cfg.max_length)
    val_ds = _build_dataset(val_sents, tokenizer, cfg.max_length)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    use_fp16 = cfg.fp16 if cfg.fp16 is not None else torch.cuda.is_available()

    args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        eval_strategy="steps",
        save_strategy="steps",
        logging_steps=cfg.logging_steps,
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=use_fp16,
        report_to=[],
        disable_tqdm=True,
        seed=cfg.seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience)],
    )
    if NotebookProgressCallback is not None:
        trainer.remove_callback(NotebookProgressCallback)

    train_result = trainer.train()
    eval_result = trainer.evaluate()

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    metrics = {
        "train": train_result.metrics,
        "eval": eval_result,
        "n_train": len(train_sents),
        "n_val": len(val_sents),
        "val_perplexity": float(np.exp(eval_result["eval_loss"])),
        "model_dir": str(out_dir),
        "config": cfg.__dict__,
        "train_loss": train_result.training_loss,
        "eval_loss": eval_result["eval_loss"],
        "val_perplexity": float(np.exp(eval_result["eval_loss"])),
        "n_train": len(train_sents),
        "n_val": len(val_sents),
        "output_dir": str(out_dir),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "log_history": trainer.state.log_history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    return metrics
