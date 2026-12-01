#!/usr/bin/env python3
"""Evaluate a CSV/TSV sentence column with a text-file prompt."""

import argparse
import csv
import os
from pathlib import Path
import sys
import tempfile

from model_clients import Evaluator, MODELS

# Preserve large, unrelated source fields while evaluating the sentence column.
csv.field_size_limit(sys.maxsize)


def save_table(path, fields, rows, delimiter):
    """Atomically checkpoint, keeping the previous file intact if writing fails."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter=delimiter)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model", required=True, choices=MODELS)
    result.add_argument("--file", required=True, type=Path, help="UTF-8 CSV or TSV input")
    result.add_argument("--sentence_column", required=True)
    result.add_argument("--prompt", required=True, type=Path, help="UTF-8 prompt .txt file")
    result.add_argument("--result_column", required=True)
    result.add_argument("--reasoning", choices=("yes", "no"), default="yes")
    result.add_argument("--reasoning_text_column", default=None)
    result.add_argument("--reasoning_column", default=None)
    result.add_argument("--output", type=Path, help="Default: <input>_<model>_evaluated.<ext>")
    result.add_argument("--overwrite", action="store_true", help="Re-evaluate populated result cells")
    result.add_argument("--max_tokens", type=int, default=16384, help="Output budget including reasoning")
    return result


def run(args, evaluator_factory=Evaluator):
    source = args.file.expanduser().resolve()
    prompt_path = args.prompt.expanduser().resolve()
    if source.suffix.lower() not in (".csv", ".tsv"):
        raise ValueError("--file must be a .csv or .tsv file.")
    if args.max_tokens <= 0:
        raise ValueError("--max_tokens must be positive.")
    if not args.result_column.strip() or args.result_column == args.sentence_column:
        raise ValueError("Choose a nonempty result column different from the sentence column.")
    reasoning_column = args.reasoning_column or f"{args.result_column}_reasoning"
    reasoning_text_column = args.reasoning_text_column or f"{args.result_column}_reasoning_text"
    if args.reasoning == "yes" and len({reasoning_column, reasoning_text_column, args.sentence_column, args.result_column}) != 4:
        raise ValueError("Sentence, answer, reasoning text and token columns must differ.")
    prompt = prompt_path.read_text(encoding="utf-8-sig")
    if not prompt.strip():
        raise ValueError("Prompt file is empty.")
    delimiter = "\t" if source.suffix.lower() == ".tsv" else ","
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fields = reader.fieldnames
        if not fields or len(set(fields)) != len(fields):
            raise ValueError("Input must have a header with unique column names.")
        if args.sentence_column not in fields:
            raise ValueError(f"Sentence column not found. Available columns: {', '.join(fields)}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError("Input contains rows with a different number of fields than the header.")
    new_columns = [args.result_column] + ([reasoning_text_column, reasoning_column] if args.reasoning == "yes" else [])
    for column in new_columns:
        if column not in fields:
            fields.append(column)
            for row in rows:
                row[column] = ""
    output = (args.output.expanduser().resolve() if args.output else
              source.with_name(f"{source.stem}_{args.model}_evaluated{source.suffix}"))
    if output == prompt_path:
        raise ValueError("Output must not overwrite the prompt file.")
    if output.exists() and output != source:
        raise ValueError(f"Output already exists: {output}. To continue it, pass that path "
                         "as both --file and --output (with the same model and prompt).")
    if output.suffix.lower() != source.suffix.lower():
        raise ValueError("Output extension must match the input extension.")
    pending = [(index, row) for index, row in enumerate(rows, 1)
               if row[args.sentence_column].strip()
               and (args.overwrite or not row[args.result_column].strip())]
    evaluator = evaluator_factory(args.model, args.max_tokens) if pending else None
    output.parent.mkdir(parents=True, exist_ok=True)
    save_table(output, fields, rows, delimiter)
    print(f"Model: {args.model}; effort: medium; pending: {len(pending)}; output: {output}", flush=True)
    for index, row in pending:
        try:
            answer, reasoning_tokens, reasoning_text = evaluator.evaluate(
                prompt, row[args.sentence_column], store_reasoning=args.reasoning == "yes")
        except Exception as exc:
            raise RuntimeError(f"Data row {index} failed; earlier results are saved in {output}. {exc}") from exc
        row[args.result_column] = answer
        if args.reasoning == "yes":
            row[reasoning_text_column] = reasoning_text
            row[reasoning_column] = reasoning_tokens if reasoning_tokens is not None else ""
        save_table(output, fields, rows, delimiter)
        print(f"Saved data row {index}/{len(rows)}", flush=True)
    print(f"Done: {output}")
    return output


def main():
    args = parser().parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        print("\nInterrupted. Completed rows remain saved in the output file.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
