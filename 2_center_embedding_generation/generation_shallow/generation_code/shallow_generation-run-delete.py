from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

from transformers import GenerationConfig
from shallow_generation_helpers import Shallow_generate

prompt_data = {}
with open(SCRIPT_DIR / 'preamble.txt', 'r', encoding='utf-8') as f:
    prompt_data['preamble'] = f.read().splitlines()
with open(SCRIPT_DIR / 'condition.txt', 'r', encoding='utf-8') as f:
    prompt_data['condition'] = f.read().splitlines()

PATH_TO_STORY_PREAMS = str(SCRIPT_DIR / "story_prompts.txt")
instructions_with_types = [
#    (PATH_TO_STORY_PREAMS, "story"),
    ("", "noprompt")
#    ("The following is a grammatical and plausible English sentence:", "instruction"),
]
temperatures = [1.0, 0.1]

gpt_models = ['gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl']
llama_models = ["meta-llama/Meta-Llama-3-8B", "meta-llama/Meta-Llama-3-70B", "meta-llama/Llama-2-13b-hf", "meta-llama/Llama-2-70b-hf"]
other_models = ["allenai/OLMo-2-0325-32B", "mistralai/Mixtral-8x7B-v0.1"]
open_source_models = ["google/gemma-3-27b-it", "openai/gpt-oss-20b"]
frontier_models = ["gpt-5", "gemini-3-flash-preview"]

# Choose selection of models
model_names = ['CHOOSE_YOUR_MODELS']

MAX_TRIES = 5
THINKING = "minimal"

model_configs = {
    "gpt-5": {
        "type": "api_openai",
        "reasoning_effort": THINKING,
        "max_iter_tries": MAX_TRIES,
    },
    "gemini-3-flash-preview": {
        "type": "api_gemini",
        "reasoning_effort": THINKING,
        "max_iter_tries": MAX_TRIES
    },
    "google/gemma-3-27b-it": {
        "type": "hf_gemma",
    },
    "openai/gpt-oss-20b": {
        "type": "hf_gpt_oss",
        "max_iter_tries": MAX_TRIES,
    },
}

system_prompt = ""

num_return_sequences = 1
max_new_tokens = 64
top_p = 0.95
seeds = [1, 12, 123]
BASE_SAVE_PATH = r"DEFINE_YOUR_PATH"


generation_config = GenerationConfig(
    max_new_tokens=max_new_tokens,
    num_return_sequences=num_return_sequences,
    do_sample=True,
    top_p=top_p,
)


gen = Shallow_generate(
    model_names,
    prompt_data,
    num_return_sequences=num_return_sequences,
    generation_config=generation_config,
    seeds=seeds,
    loud=True,
    model_configs=model_configs,
    system_prompt=system_prompt, 
)


gen.shallow_generate(
    save_path=BASE_SAVE_PATH,
    instructions_with_types=instructions_with_types,
    temperatures=temperatures,
)
