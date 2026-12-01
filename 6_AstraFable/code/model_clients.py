"""Provider adapters for independent sentence evaluations at medium effort."""

import os
import json
import shutil
import subprocess
import warnings

MODELS = ("gpt-6-astra", "claude-fable-5-2")


class Evaluator:
    def __init__(self, model, max_tokens=16384):
        self.model = model
        self.max_tokens = max_tokens
        if model == MODELS[0]:
            if not os.environ.get("OPENAI_API_KEY"):
                raise ValueError("Set OPENAI_API_KEY in your terminal before running.")
            from openai import OpenAI
            self.client = OpenAI(max_retries=3, timeout=600)
        elif model == MODELS[1]:
            self.ant_path = shutil.which("ant")
            if not self.ant_path:
                raise ValueError("Install Claude CLI: brew install anthropics/tap/ant; then ant auth login")
        else:
            raise ValueError(f"Unsupported model: {model}")

    def evaluate(self, prompt, sentence, store_reasoning=False):
        reasoning_text = ""
        if self.model == MODELS[0]:
            response = self.client.responses.create(
                model=self.model,
                instructions=prompt,
                input=sentence,
                reasoning={"effort": "medium", **({"summary": "auto"} if store_reasoning else {})},
                max_output_tokens=self.max_tokens,
            )
            if response.status != "completed":
                raise RuntimeError(f"Response was {response.status}; try increasing --max_tokens.")
            answer = response.output_text
            if store_reasoning:
                reasoning_text = "\n".join(part.text for item in response.output
                    if item.type == "reasoning" for part in item.summary
                    if part.type == "summary_text")
            token_field = "reasoning_tokens"
        else:
            payload = {
                "model": self.model,
                "system": "\\" + prompt if prompt.startswith("@") else prompt,
                "messages": [{"role": "user", "content":
                              "\\" + sentence if sentence.startswith("@") else sentence}],
                "output_config": {"effort": "medium"},
                "max_tokens": self.max_tokens,
            }
            if store_reasoning:
                payload["thinking"] = {"type": "adaptive", "display": "summarized"}
            # Use the login profile, not an API key inherited from the shell.
            environment = os.environ.copy()
            environment.pop("ANTHROPIC_API_KEY", None)
            environment.pop("ANTHROPIC_AUTH_TOKEN", None)
            try:
                result = subprocess.run(
                    [self.ant_path, "messages", "create", "--format", "json"],
                    input=json.dumps(payload), capture_output=True, text=True,
                    timeout=600, check=False, env=environment,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("ant timed out after 600 seconds.") from exc
            if result.returncode:
                raise RuntimeError(f"ant exited with code {result.returncode}: "
                                   f"{result.stderr.strip() or 'check ant auth login'}")
            try:
                response = json.loads(result.stdout)
            except json.JSONDecodeError as exc:
                raise RuntimeError("ant returned invalid JSON.") from exc
            if response.get("stop_reason") != "end_turn":
                raise RuntimeError(f"Response stopped with {response.get('stop_reason')}; "
                                   "if max_tokens, increase --max_tokens.")
            answer = "\n".join(block["text"] for block in response.get("content", [])
                               if block.get("type") == "text")
            if store_reasoning:
                reasoning_text = "\n".join(block.get("thinking", "")
                    for block in response.get("content", []) if block.get("type") == "thinking")
            token_field = "thinking_tokens"
        if not answer or not answer.strip():
            raise RuntimeError("Model returned no answer text.")
        usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
        details = usage.get("output_tokens_details") if isinstance(usage, dict) else getattr(usage, "output_tokens_details", None)
        reasoning_tokens = (details.get(token_field) if isinstance(details, dict)
                            else getattr(details, token_field, None))
        if type(reasoning_tokens) is not int or reasoning_tokens < 0:
            reasoning_tokens = None
            warnings.warn("Provider did not report reasoning-token usage; saving a blank count.",
                          RuntimeWarning, stacklevel=2)
        return answer, reasoning_tokens, reasoning_text
