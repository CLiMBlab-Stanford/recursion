import time, os, csv, sys, logging
import torch
from pathlib import Path
from transformers import set_seed, AutoModelForCausalLM, GenerationConfig, AutoTokenizer, BitsAndBytesConfig
import accelerate
from openai import OpenAI
from google import genai

CURRENT_DIR = Path(__file__).resolve().parent

EVAL_DIR = (CURRENT_DIR.parents[2] / "1_evaluate_lm_scorers/evaluation_code/claude").resolve()

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from evaluate_utils import load_sentencizer, sentencize
from model_generation_specs import (
    generate_hf_gemma,
    generate_hf_gpt_oss,
    generate_api_openai,
    generate_api_gemini,
)


class Shallow_generate:
    def __init__(self, model_names, prompt_data, num_return_sequences, generation_config,
                 seeds=None, loud=True, model_configs=None, system_prompt=None):
        self.model_names = model_names
        self.prompt_data = prompt_data
        self.num_return_sequences = num_return_sequences
        self.generation_config = generation_config
        self.seeds = seeds or [123]
        self.model_configs = model_configs or {}
        self.system_prompt = system_prompt or ""
        self.data = []
        self.loud = loud
        self.nlp = load_sentencizer()

        if loud:
            logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout, force=True)
        else:
            logging.disable(logging.CRITICAL)

    def _get_model_type(self, model_name):
        return self.model_configs.get(model_name, {}).get("type", "hf_standard")

    def _load_model(self, model_name):
        model_cfg = self.model_configs.get(model_name, {})
        quant_mode = model_cfg.get("quantization", None)

        quantization_config = None
        if quant_mode == "4bit":
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        elif quant_mode == "8bit":
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_enable_fp32_cpu_offload=True,
            )

        #quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        t = time.monotonic()
        logging.info(f"Model {model_name}. \n Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left", add_bos_token=True)
        logging.info(f"Complete... {time.monotonic() - t}s")
        sys.stdout.flush()
        t = time.monotonic()
        logging.info("Loading model...")

        kwargs = dict(
            pad_token_id=tokenizer.eos_token_id,
            #is_decoder=True,
            device_map="auto",
            torch_dtype="auto")

        if quantization_config is not None:
            kwargs["quantization_config"] = quantization_config

        model = AutoModelForCausalLM.from_pretrained(
            model_name, **kwargs)

        logging.info(f"Model loaded... {time.monotonic() - t}s")
        sys.stdout.flush()
        tokenizer.pad_token_id = tokenizer.eos_token_id
        return model, tokenizer

    def _init_api_client(self, model_type):
        if model_type == "api_openai":
            return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        return genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

    def _prompts_for_instruction(self, instruction):
        if instruction is None:
            instruction = ""
        n = len(self.prompt_data['preamble'])
        try:
            is_file = Path(instruction).is_file()
        except (TypeError, OSError):
            is_file = False

        if is_file:
            with open(instruction, 'r', encoding='utf-8') as f:
                lines = [line.strip() for line in f.readlines()]
            if len(lines) < n:
                lines.extend([""] * (n - len(lines)))
            else:
                lines = lines[:n]
            prompts = [f'{line} {p}'.strip() if line else p for line, p in zip(lines, self.prompt_data['preamble'])]
            return prompts, lines

        # Not a file
        instruction = str(instruction)
        prompts = [f'{instruction} {p}'.strip() if instruction else p for p in self.prompt_data['preamble']]
        return prompts, instruction

    def _generate_hf_standard(self, model, tokens, tokenizer, generation_config):
        logging.info("Beginning generations...")
        t = time.monotonic()
        curr = []
        for seed in self.seeds:
            set_seed(seed)
            generation = model.generate(**tokens, generation_config=generation_config).to(model.device)
            curr.extend(generation)
        logging.info(f"Model complete... {time.monotonic() - t}s")
        sys.stdout.flush()
        t = time.monotonic()
        logging.info("Decoding...")
        output = tokenizer.batch_decode(curr, skip_special_tokens=True)
        logging.info(f"Finished decoding... {time.monotonic() - t}s")
        sys.stdout.flush()
        return output

    def _prune_hf_standard(self, model_name, instruction, outputs):
        rows = []
        logging.info("Sentencizer starting process.")
        sys.stdout.flush()
        t = time.monotonic()
        n = len(self.prompt_data["preamble"])
        nrs = self.num_return_sequences
        for i, output in enumerate(outputs):
            output = str(output)
            pream = self.prompt_data["preamble"][(i // nrs) % n]
            cond = self.prompt_data["condition"][(i // nrs) % n]
            seed = self.seeds[i // (n * nrs)] if (i // (n * nrs)) < len(self.seeds) else self.seeds[-1]
            instr = instruction[(i // nrs) % n] if isinstance(instruction, list) else instruction
            if pream.lower() in output.lower():
                pos = output.lower().find(pream.lower())
                start = pos + len(pream)
                if start < len(output) and output[start] in ' \t\n.':
                    start += 1
                continuation = output[start:]
            else:
                continuation = output
            response = sentencize(continuation, self.nlp, pream, instr)
            logging.info(f"({i}): {response}\n")
            rows.append([model_name, cond, instr, pream, response, output, seed, 0, 0, 0])
        logging.info(f"Sentencizer complete... {time.monotonic() - t}s")
        sys.stdout.flush()
        return rows

    def shallow_generate(self, save_path=None, instructions_with_types=None, temperatures=None):
        if instructions_with_types is None:
            instructions_with_types = [("", "default")]
        if temperatures is None:
            temperatures = [getattr(self.generation_config, 'temperature', 1.0)]

        n_pre = len(self.prompt_data.get('preamble', []))
        n_cond = len(self.prompt_data.get('condition', []))
        if n_pre == 0:
            raise ValueError("prompt_data['preamble'] is empty")
        if n_cond != n_pre:
            raise ValueError("prompt_data['condition'] length must match prompt_data['preamble']")

        header = [["Model", "Condition", "Prompt", "Preamble", "Response_Pruned", "Response_Full",
                   "Seed", "Input Tokens", "Reasoning Tokens", "Output Tokens"]]
        logging.info("Starting...")

        for model_name in self.model_names:
            model_type = self._get_model_type(model_name)
            model_safe = model_name.replace("/", "_")
            model_cfg = self.model_configs.get(model_name, {})
            logging.info(f"--- Processing model: {model_name} ({model_type}) ---")

            if model_type in ("api_openai", "api_gemini"):
                client = self._init_api_client(model_type)
                for instruction, instruction_type in instructions_with_types:
                    prompts, instruction_for_csv = self._prompts_for_instruction(instruction)
                    fn = generate_api_openai if model_type == "api_openai" else generate_api_gemini
                    rows = fn(client, model_name, prompts, self.prompt_data["condition"],
                              instruction_for_csv, self.system_prompt, self.seeds, model_cfg, self.nlp)
                    if save_path:
                        p = Path(save_path)
                        out_path = p.parent / f"{p.stem}_{model_safe}_{instruction_type}{p.suffix}"
                        self.out(out_path, header + rows)
                        logging.info(f"Wrote CSV to {out_path}")

            elif model_type in ("hf_gemma", "hf_gpt_oss"):
                model, tokenizer = self._load_model(model_name)
                for instruction, instruction_type in instructions_with_types:
                    prompts, instruction_for_csv = self._prompts_for_instruction(instruction)
                    for temp in temperatures:
                        logging.info(f"  Combination: type={instruction_type}, temp={temp}")
                        fn = generate_hf_gemma if model_type == "hf_gemma" else generate_hf_gpt_oss
                        args = [model, tokenizer, model_name, prompts, self.prompt_data["condition"],
                                instruction_for_csv, self.system_prompt, self.seeds, temp,
                                self.generation_config.max_new_tokens]
                        if model_type == "hf_gpt_oss":
                            args.append(model_cfg)
                        args.append(self.nlp)
                        rows = fn(*args)
                        if save_path:
                            p = Path(save_path)
                            out_path = p.parent / f"{p.stem}_{model_safe}_{temp}_{instruction_type}{p.suffix}"
                            self.out(out_path, header + rows)
                            logging.info(f"Wrote CSV to {out_path}")
                del model, tokenizer
                torch.cuda.empty_cache()

            else:  # Default hf_standard
                model, tokenizer = self._load_model(model_name)
                tokens = None
                for instruction, instruction_type in instructions_with_types:
                    prompts, instruction_for_csv = self._prompts_for_instruction(instruction)
                    tokens = tokenizer(prompts, return_tensors='pt', padding=True).to(model.device)
                    for temp in temperatures:
                        config_dict = self.generation_config.to_dict()
                        config_dict['temperature'] = temp
                        gen_config = GenerationConfig(**config_dict)
                        logging.info(f"  Combination: type={instruction_type}, temp={temp}")
                        outputs = self._generate_hf_standard(model, tokens, tokenizer, gen_config)
                        rows = self._prune_hf_standard(model_name, instruction_for_csv, outputs)
                        if save_path:
                            p = Path(save_path)
                            out_path = p.parent / f"{p.stem}_{model_safe}_{temp}_{instruction_type}{p.suffix}.csv"
                            self.out(out_path, header + rows)
                            logging.info(f"Wrote CSV to {out_path}")
                del model, tokenizer
                if tokens is not None:
                    del tokens
                torch.cuda.empty_cache()

        logging.info("All models done.")

    def out(self, filepath, data=None):
        rows = data if data is not None else self.data
        with open(filepath, 'w', newline='') as csvfile:
            csv.writer(csvfile).writerows(rows)
