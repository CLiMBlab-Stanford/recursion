from pathlib import Path
import sys

EVAL_DIR = Path(__file__).resolve().parents[3] / "1_evaluate_lm_scorers" / "evaluation_code" / "claude"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import logging
import torch
from transformers import set_seed
from google.genai import types
from evaluate_utils import is_altered, strip_preamble, sentencize


def _set_seed(seed):
    set_seed(seed)
    torch.manual_seed(seed)


def generate_hf_gemma(model, tokenizer, model_name, preambles, conditions,
                      instruction_for_csv, system_prompt, seeds, temperature, max_new_tokens, nlp):
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    rows = []

    for seed in seeds:
        _set_seed(seed)
        for i, (preamble_text, cond) in enumerate(zip(preambles, conditions)):
            instr = instruction_for_csv[i] if isinstance(instruction_for_csv, list) else instruction_for_csv
            preamble = f"{preamble_text}..."
            msg = [{"role": "user", "content": system_prompt + "\n\n" + preamble}]

            text = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

            num_input_tokens = len(tokenizer(preamble, return_tensors="pt")["input_ids"].flatten())
            response_full, response_pruned, num_output_tokens = "", "", 0

            try:
                out = model.generate(
                    **model_inputs, max_new_tokens=max_new_tokens,
                    temperature=temperature, do_sample=(temperature > 0), pad_token_id=pad_id,
                )
                output_ids = out[0][model_inputs["input_ids"].shape[1]:].tolist()
                response_full = tokenizer.decode(output_ids, skip_special_tokens=True)
                response_pruned = sentencize(response_full.strip(), nlp, preamble_text, instr)
                num_output_tokens = len(tokenizer(response_pruned, return_tensors="pt")["input_ids"].flatten())
            except Exception as e:
                logging.info(f"  Error: {e}")
                response_pruned, response_full = "ERROR", str(e)

            logging.info(f"({i}): {response_pruned}")
            rows.append([model_name, cond, instr, preamble_text, response_pruned, response_full, seed,
                         num_input_tokens, 0, num_output_tokens])
    return rows


def generate_hf_gpt_oss(model, tokenizer, model_name, preambles, conditions,
                        instruction_for_csv, system_prompt, seeds, temperature, max_new_tokens, model_cfg, nlp):
    reason_flag = "<|channel|>analysis<|message|>"
    flag_depth = 3
    start_flag = "<|start|>user<|message|>"
    end_flag = "<|end|>"
    final_flag = "<|start|>assistant<|channel|>final<|message|>"
    analysis_start_flag = "<|start|>assistant<|channel|>analysis<|message|>"
    max_iter_tries = model_cfg.get("max_iter_tries", 5)
    rows = []

    for seed in seeds:
        for i, (preamble_text, cond) in enumerate(zip(preambles, conditions)):
            instr = instruction_for_csv[i] if isinstance(instruction_for_csv, list) else instruction_for_csv
            preamble = f"{preamble_text}..."
            curr_iter, cur_seed, valid = 1, seed, False
            response, final_out = "", "Unknown"

            while curr_iter <= max_iter_tries and not valid:
                _set_seed(cur_seed)
                logging.info(f"Sentence {i}, iteration {curr_iter}")
                messages = [
                    {"role": "system", "content": "Reasoning: minimal\n\n" + system_prompt},
                    {"role": "user", "content": preamble},
                    {"role": "user", "content": reason_flag * flag_depth},
                ]

                inputs = tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,

                    ).to(model.device)

                outputs = model.generate(**inputs,
                                         temperature=temperature,
                                         max_new_tokens=max_new_tokens,
                                         do_sample=(temperature > 0))

                response = tokenizer.decode(outputs[0])

                if (f"{reason_flag}{end_flag}" in response
                        and final_flag in response
                        and analysis_start_flag not in response):
                    valid = True
                else:
                    logging.info(f"Bad response, resampling.")
                    curr_iter += 1
                    cur_seed += 1

            try:
                reasoning = response.split(reason_flag)[-1].strip().split(end_flag)[0].strip()
            except Exception:
                reasoning = "Unknown"

            num_input_tokens = len(tokenizer(preamble, return_tensors="pt")["input_ids"].flatten())
            num_reasoning_tokens = len(tokenizer(reasoning, return_tensors="pt")["input_ids"].flatten())

            if final_flag in response and "<|return|>" in response:
                final_out = response.split(final_flag)[-1].strip().split("<|return|>")[0].strip()
                final_out = strip_preamble(final_out, preamble[:-3])
                final_out = sentencize(final_out, nlp, preamble_text, instr)
                num_output_tokens = len(tokenizer(final_out, return_tensors="pt")["input_ids"].flatten())
            else:
                logging.info("--- Difficulty parsing output! ---")
                final_out, num_reasoning_tokens, num_output_tokens = "Unknown", -1, -1

            if reasoning == "Unknown":
                num_reasoning_tokens = -1

            response_full = response[response.find(start_flag):]
            logging.info(f"({i}): {final_out}")
            rows.append([model_name, cond, instr, preamble_text, final_out, response_full, cur_seed,
                         num_input_tokens, num_reasoning_tokens, num_output_tokens])
    return rows



def _api_generate_loop(query_fn, model_name, preambles, conditions,
                       instruction_for_csv, seeds, max_iter_tries, nlp):
    rows = []
    for seed in seeds:
        for i, (preamble, cond) in enumerate(zip(preambles, conditions)):
            instr = instruction_for_csv[i] if isinstance(instruction_for_csv, list) else instruction_for_csv
            curr_iter, cur_seed, altered = 1, seed, True
            pruned, out_text, in_t, reason_t, out_t = "", "", 0, 0, 0
            while curr_iter <= max_iter_tries and altered:
                logging.info(f"Sentence {i}, iteration {curr_iter}")
                out_text, in_t, reason_t, out_t = query_fn(preamble, cur_seed)
                if is_altered(preamble, out_text):
                    curr_iter += 1
                    cur_seed += 1
                    pruned = "[Sentence alteration!]"
                else:
                    pruned = sentencize(strip_preamble(out_text.strip(), preamble), nlp, preamble, instr)
                    altered = False
            logging.info(f"({i}): {pruned}")
            rows.append([model_name, cond, instr, preamble, pruned, out_text, cur_seed, in_t, reason_t, out_t])
    return rows


def generate_api_openai(client, model_name, preambles, conditions,
                        instruction_for_csv, system_prompt, seeds, model_cfg, nlp):
    reasoning_effort = model_cfg.get("reasoning_effort", "minimal")
    max_iter_tries = model_cfg.get("max_iter_tries", 5)
    messages_base = [{"role": "system", "content": system_prompt}]

    def query_fn(preamble, seed):
        response = client.chat.completions.create(
            model=model_name,
            messages=messages_base + [{"role": "user", "content": preamble}],
            reasoning_effort=reasoning_effort,
            seed=seed,
        )
        return (
            str(response.choices[0].message.content),
            response.usage.prompt_tokens,
            response.usage.completion_tokens_details.reasoning_tokens,
            response.usage.completion_tokens,
        )

    return _api_generate_loop(query_fn, model_name, preambles, conditions,
                              instruction_for_csv, seeds, max_iter_tries, nlp)


def generate_api_gemini(client, model_name, preambles, conditions,
                        instruction_for_csv, system_prompt, seeds, model_cfg, nlp):
    reasoning_effort = model_cfg.get("reasoning_effort", "minimal")
    max_iter_tries = model_cfg.get("max_iter_tries", 5)
    thinking_config = (
        types.ThinkingConfig(include_thoughts=True, thinking_budget=0)
        if reasoning_effort == "minimal"
        else types.ThinkingConfig(include_thoughts=True)
    )
    gen_config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        thinking_config=thinking_config,
    )

    def query_fn(preamble, seed):
        response = client.models.generate_content(
            model=model_name,
            contents=preamble,
            config=types.GenerateContentConfig(
                system_instruction=gen_config.system_instruction,
                thinking_config=thinking_config,
                seed=seed,
            ),
        )
        answer = ""
        for part in response.candidates[0].content.parts:
            if part.text and not part.thought:
                answer = part.text
        usage = response.usage_metadata
        return (
            answer,
            usage.prompt_token_count,
            getattr(usage, "thoughts_token_count", None) or 0,
            usage.candidates_token_count,
        )

    return _api_generate_loop(query_fn, model_name, preambles, conditions,
                              instruction_for_csv, seeds, max_iter_tries, nlp)
