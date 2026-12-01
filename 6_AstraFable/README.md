# Astra and Fable evaluation

Sentence scoring and comparison with Claude Sonnet 4.

- `code/`: evaluation code and tests.
- `dataset/`: input data.
- `prompt/`: evaluation prompts.
- `results/`: scores, run prompts, and settings.
- `analysis/`: R scripts, summary tables, and figures.

Run `python3 evaluate.py --help` for evaluation options. See [code/README.md](code/README.md) for setup.

Analyses use `merged.csv`. The thinking-mode results also retain `evaluated_before_merge.csv`, whose `gpt6` values differ.
