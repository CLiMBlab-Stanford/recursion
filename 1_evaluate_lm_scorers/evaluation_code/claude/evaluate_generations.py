import os
import sys
import glob
import logging
import multiprocessing

_script_dir = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_script_dir)
if _parent not in sys.path:
    sys.path.insert(0, _parent)

from claude_annotation_guide import ClaudeAnnotate
import pandas as pd

from evaluate_utils import make_sentence_for_claude


### CONFIGURE THESE ###
BASE_SAVE_PATH = r"PATH_TO_CSV"
EVAL_OUT_PREFIX = "Evaluated_"
PROMPT_PATH = r"PATH_TO_PROMPT.txt"

LOG_DIR = r"/LOG/DIRECTORY/"
identity_pattern = "pattern_here"  # Pattern for filenames with which to evaluate.

NUM_WORKERS = 2

worker_suffix = "name_here"

def get_worker_logger(worker_id, log_dir):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(f"worker_{worker_suffix}_{worker_id}")
    logger.setLevel(logging.DEBUG)
    # Avoid adding duplicate handlers if worker() is somehow called twice
    if not logger.handlers:
        fh = logging.FileHandler(os.path.join(log_dir, f"worker_{worker_suffix}_{worker_id}.log"))
        fh.setFormatter(logging.Formatter("%(asctime)s [Worker %(name)s] %(message)s"))
        logger.addHandler(fh)
    return logger

def _response_column(df):
    for col in ("Response_Pruned", "Response_pruned"):
        if col in df.columns:
            return col
    raise KeyError("'Response_Pruned' or 'Response_pruned' column not found.")


def build_sentences(df, response_col="Response_pruned"):
    sentences = []
    for i in range(len(df)):
        pream = str(df["Preamble"][i])
        completion = str(df[response_col][i])
        sentences.append(make_sentence_for_claude(pream, completion))
    return sentences

def determine_decision_naive(output_pre, logger):
    output = output_pre.lower()

    if "true" in output and "false" in output:
        parts = output.split()
        first_word = parts[0] if parts else ""
        last_word = parts[-1] if parts else ""

        if "false" in first_word or "false" in last_word:
            decision = "False"
        elif "true" in first_word or "true" in last_word:
            decision = "True"
        else:
            decision = "Unknown"

    elif "true" in output:
        decision = "True"
    elif "false" in output:
        decision = "False"
    else:
        decision = "Unknown"

    logger.debug(f"-----\nOutput: {output}\nDecision: {decision}\n-----")
    return decision


def parse_annotations(outputs, logger):
    decisions, reasonings = [], []
    for output in outputs:
        if output is None:
            decisions.append(None)
            reasonings.append(None)
            continue

        output = str(output).strip()
        decision = determine_decision_naive(output, logger)

        if "[Sentence alteration!]" in output:
            reasoning = "Sentence alteration."
        elif "[Unknown!]" in output:
            reasoning = "Unknown."
        else:
            reasoning = output

        decisions.append(decision)
        reasonings.append(reasoning)
    return decisions, reasonings


def evaluate_one_csv(csv_path, annotator, logger, out_dir=None):
    df = pd.read_csv(csv_path)
    response_col = _response_column(df)
    sentences = build_sentences(df, response_col)

    _, output_list, _ = annotator.generate_responses(sentences)
    decisions, reasonings = parse_annotations(output_list, logger)

    df["Claude Sonnet4 Annotation"] = decisions
    df["Claude Sonnet4 Reasoning"] = reasonings

    basename = os.path.basename(csv_path)
    out_name = EVAL_OUT_PREFIX + basename
    out_dir = out_dir or os.path.dirname(os.path.abspath(csv_path))
    out_path = os.path.join(out_dir, out_name)
    df.to_csv(out_path, index=False)
    return out_path

def worker(args):
    csv_files, prompt, api_key, model, out_dir, worker_id = args

    logger = get_worker_logger(worker_id, LOG_DIR)
    logger.info(f"Starting. Assigned {len(csv_files)} file(s).")

    annotator = ClaudeAnnotate(api_key, model, prompt)

    results = []
    for csv_path in csv_files:
        logger.info(f"Processing: {csv_path}")
        try:
            out_path = evaluate_one_csv(csv_path, annotator, logger, out_dir=out_dir)
            logger.info(f"Written -> {out_path}")
            results.append((csv_path, out_path, None))
        except Exception as e:
            logger.error(f"Error on {csv_path}: {e}")
            results.append((csv_path, None, str(e)))

    logger.info("Done.")
    return results

def chunk_list(lst, n):
    """Split lst into n roughly equal chunks."""
    k, remainder = divmod(len(lst), n)
    chunks, start = [], 0
    for i in range(n):
        end = start + k + (1 if i < remainder else 0)
        if start < end:
            chunks.append(lst[start:end])
        start = end
    return chunks

def main():
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        prompt = f.read()

    api_key = os.getenv("CLAUDE_API_KEY")
    if not api_key:
        raise RuntimeError("Set CLAUDE_API_KEY!")

    base = os.path.abspath(BASE_SAVE_PATH.rstrip("/"))
    if os.path.isdir(base):
        dir_path = base
        pattern = os.path.join(dir_path, f"*{identity_pattern}*.csv" if identity_pattern else "*.csv")
    else:
        if base.endswith(".csv"):
            base = base[:-4]
        dir_path = os.path.dirname(base)
        stem = os.path.basename(base)
        pattern = os.path.join(dir_path, f"{stem}*{identity_pattern}*.csv" if identity_pattern else f"{stem}*.csv")

    csv_files = [
        f for f in sorted(glob.glob(pattern))
        if not os.path.basename(f).startswith(EVAL_OUT_PREFIX)
    ]
    if not csv_files:
        print(f"No CSVs found for pattern: {pattern}")
        return

    num_workers = min(NUM_WORKERS, len(csv_files))
    chunks = chunk_list(csv_files, num_workers)

    print(f"Found {len(csv_files)} CSV(s). Splitting across {num_workers} worker(s).")
    for i, chunk in enumerate(chunks):
        print(f"  Worker {i}: {len(chunk)} file(s)")

    worker_args = [
        (chunk, prompt, api_key, "claude-sonnet-4-20250514", dir_path, i)
        for i, chunk in enumerate(chunks)
    ]

    with multiprocessing.Pool(processes=num_workers) as pool:
        all_results = pool.map(worker, worker_args)

    successes, failures = 0, 0
    for result_list in all_results:
        for csv_path, out_path, err in result_list:
            if err:
                print(f"FAILED: {csv_path} -> {err}")
                failures += 1
            else:
                successes += 1

    print(f"\nDone. {successes} succeeded, {failures} failed.")
    print(f"Per-decision logs written to: {LOG_DIR}/worker_{worker_suffix}_<id>.log")


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
