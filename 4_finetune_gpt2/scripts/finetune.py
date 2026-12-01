import os
import sys
import argparse

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# Make sure Python can find the project root (the directory containing ce_finetune/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Optional: print the path being used
print("Project root added to sys.path:", PROJECT_ROOT)


from ce_finetune.data import load_sentences
from ce_finetune.train import FinetuneConfig, finetune

# ------------------------------------------------------------------
# Parse command-line arguments
# Example:
# python scripts/finetune.py --lr 1e-5
# ------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Fine-tune GPT-2 on center-embedded sentences."
)

parser.add_argument(
    "--lr",
    type=float,
    required=True,
    help="Learning rate for fine-tuning (e.g. 1e-5)",
)

args = parser.parse_args()

lr_str = f"{args.lr:.0e}"  # formats 1e-5 as '1e-05'
output_dir = os.path.join(PROJECT_ROOT, f"runs/gpt2-lr-{lr_str}")


# -------- 0. Load the training data ----

sentences = load_sentences(os.path.join(PROJECT_ROOT, "finetune_data/generated_dataset/10k_reordered_train.txt"))


# -------- 1. Finetuning ----------------
cfg = FinetuneConfig(
    model_name='gpt2',
    output_dir=output_dir,
    train_sentences=sentences,
    val_split=0.1,
    epochs=10,
    batch_size=4,
    grad_accum=4,
    early_stopping_patience=5,
    seed=0,
    lr=args.lr,
    max_length=128,
    eval_steps=20,
    save_steps=20,
    logging_steps=20,
    fp16=False,
)
metrics = finetune(cfg)

print("\nTraining complete.")
print("Validation perplexity:", metrics["val_perplexity"])
print("Number of training examples:", metrics["n_train"])
print("Number of validation examples:", metrics["n_val"])
print("Best checkpoint:", metrics["best_model_checkpoint"])