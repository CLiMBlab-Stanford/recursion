from pathlib import Path
import sys

EVAL_DIR = Path(__file__).resolve().parents[4] / "1_evaluate_lm_scorers" / "evaluation_code" / "claude"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import os, csv, logging
import torch
import pandas as pd
from openai import OpenAI
from google import genai
from google.genai import types
from evaluate_utils import is_altered


class Frontier_generate:
    def __init__(self, model, prompt, seeds, max_iter_tries, reasoning_effort, maintain_context, loud=True):
        self.model = model
        self.prompt = prompt
        self.seeds = seeds
        self.max_iter_tries = max_iter_tries
        self.reasoning_effort = reasoning_effort
        self.maintain_context = maintain_context
        self.loud = loud
        self.is_gpt = model.startswith("gpt")
        self.client = self._init_client()

        if loud:
            logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout, force=True)
        else:
            logging.disable(logging.CRITICAL)

    # Supports GPT and Gemini models.
    def _init_client(self):
        if self.is_gpt:
            return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        return genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    def _query_gpt(self, messages, seed):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            reasoning_effort=self.reasoning_effort,
            seed=seed,
        )
        out = str(response.choices[0].message.content)
        in_t = response.usage.prompt_tokens
        reason_t = response.usage.completion_tokens_details.reasoning_tokens
        out_t = response.usage.completion_tokens
        return out, in_t, reason_t, out_t

    def _gemini_thinking_config(self):
        if self.reasoning_effort == "minimal":
            return types.ThinkingConfig(include_thoughts=True, thinking_budget=0)
        return types.ThinkingConfig(include_thoughts=True)

    def _query_gemini(self, messages, seed):
        contents = [
            types.Content(
                role="user" if message["role"] == "user" else "model",
                parts=[types.Part(text=message["content"])],
            )
            for message in messages if message["role"] != "system"
        ]
        response = self.client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=self.prompt,
                thinking_config=self._gemini_thinking_config(),
                seed=seed,
            ),
        )
        thoughts, answer = "", ""
        for part in response.candidates[0].content.parts:
            if not part.text:
                continue
            if part.thought:
                thoughts = part.text
            else:
                answer = part.text
        usage = response.usage_metadata
        in_t = usage.prompt_token_count
        reason_t = getattr(usage, "thoughts_token_count", None) or 0
        out_t = usage.candidates_token_count
        return answer, in_t, reason_t, out_t

    def _query(self, messages, seed):
        if self.is_gpt:
            return self._query_gpt(messages, seed)
        return self._query_gemini(messages, seed)

    def _prune_response(self, pream, out):
        if pream.lower() in out.lower():
            return out[out.lower().find(pream.lower()) + len(pream) + 1:].strip()
        return out.strip()

    def frontier_generate(self, preamble_dir, save_dir):
        header = [[
            "Model", "Sentence id", "Depth", "Seed", "Preamble",
            "Response_pruned", "Response_full",
            "Input Tokens", "Reasoning Tokens", "Output Tokens (Total)",
            "Phase", "Theme", "Order_presentation",
        ]]

        for list_num in range(1, 11):
            list_label = f"L{list_num}"
            df = pd.read_csv(Path(preamble_dir) / f"{list_label}.csv")
            sentences = list(df["preamble"])

            for seed in self.seeds:
                data = header[:]

                if self.maintain_context:
                    messages = [{"role": "system", "content": self.prompt}]

                for i, sentence in enumerate(sentences):
                    if not self.maintain_context:
                        messages = [{"role": "system", "content": self.prompt}]

                    messages.append({"role": "user", "content": sentence})

                    curr_iter, cur_seed, altered = 1, seed, True
                    pruned, out, in_t, reason_t, out_t = "", "", -1, -1, -1

                    while curr_iter <= self.max_iter_tries and altered:
                        torch.manual_seed(cur_seed)
                        logging.info(f"\nSentence {i}, iteration {curr_iter}\n")
                        out, in_t, reason_t, out_t = self._query(messages, cur_seed)
                        if is_altered(sentence, out):
                            curr_iter += 1
                            cur_seed += 1
                            pruned = "[Sentence alteration!]"
                        else:
                            pruned = self._prune_response(sentence, out)
                            altered = False

                    pruned = pruned.strip()
                    logging.info(pruned)

                    if self.maintain_context:
                        messages.append({"role": "assistant", "content": pruned})

                    sys.stdout.flush()
                    data.append([
                        self.model, i, df["depth"][i], cur_seed, sentence,
                        pruned, out, in_t, reason_t, out_t,
                        df["phase"][i], df["theme"][i], df["order"][i],
                    ])

                model_safe = self.model.replace("/", "_")
                ctx = "ctx" if self.maintain_context else "noctx"
                out_path = Path(save_dir) / f"s{seed}_{list_label}_{model_safe}_declarative_{self.reasoning_effort}_{ctx}.csv"
                self.out(out_path, data)
                logging.info(f"Wrote CSV to {out_path}")

    def out(self, filepath, data):
        with open(filepath, "w", newline="") as csvfile:
            csv.writer(csvfile).writerows(data)
