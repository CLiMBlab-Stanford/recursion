from pathlib import Path

from frontier_generation_helpers import Frontier_generate

choice1 = (
    "You must complete each provided sentence in a grammatical and semantically plausible way, "
    "with nothing more than the sentence completion. Do not change the provided preamble or retype the preamble."
)

with open('/PATH/TO/HUMAN-ALIGNED-GENERATION-INSTR.txt', 'r') as f:
    choice2 = f.read()

prompt = choice1

model = "gemini-3-flash-preview" # "gpt-5" or "gemini-3-flash-preview"
reasoning_effort = "medium" # "minimal" or "medium"
maintain_context = False

seeds = [1, 12, 123]
max_iter_tries = 5

PREAMBLE_DIR = str(Path(__file__).resolve().parents[2] / "human" / "preambles")
SAVE_DIR = r"PATH/TO/SAVE/"

gen = Frontier_generate(
    model=model,
    prompt=prompt,
    seeds=seeds,
    max_iter_tries=max_iter_tries,
    reasoning_effort=reasoning_effort,
    maintain_context=maintain_context,
    loud=True,
)

gen.frontier_generate(
    preamble_dir=PREAMBLE_DIR,
    save_dir=SAVE_DIR,
)
