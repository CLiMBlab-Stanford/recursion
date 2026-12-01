# Sentence evaluation

`evaluate_sentences.py` scores CSV/TSV sentences using the provider adapters in `model_clients.py`.

Install dependencies with `python3 -m pip install -r requirements.txt`. GPT uses `OPENAI_API_KEY`; Claude uses an authenticated `ant` CLI.

From this directory:

```sh
python3 evaluate_sentences.py \
  --model gpt-6-astra \
  --file ../dataset/claude_deep_synthetic.csv \
  --sentence_column sentence \
  --prompt ../results/deep_synthetic_gpt6/prompt.txt \
  --result_column gpt6
```

Results are saved after each sentence. To resume, pass the result file as both `--file` and `--output`; completed rows are skipped. Keep the same model, prompt, and result column.

Use `--help` for options. Run offline tests with `python3 -m unittest discover -s . -p 'test_*.py'`.
