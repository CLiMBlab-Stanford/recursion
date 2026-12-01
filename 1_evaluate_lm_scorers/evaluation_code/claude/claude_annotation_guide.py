import anthropic
import argparse
import json
from typing import List
import pandas as pd

class ClaudeAnnotate:
    def __init__(self, api_key, model_name, system_message):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.sentences = None
        self.model_name = model_name
        self.system_message = system_message

    def generate_one_response(self, user_message, track_output_tokens=False):
        """Generate a response from Claude Sonnet 4."""
        response = self.client.messages.create(
            model=self.model_name,
            temperature=1,
            max_tokens=1050,
            system=self.system_message,
            thinking={
                "type": "enabled",
                "budget_tokens": 1024
            },
            messages=[
                {"role": "user", "content": "S: " + user_message + "\nOutput: "}

            ],
            service_tier="auto"
        )
        thinking, output = None, None
        for block in response.content:
            if block.type == "thinking":
                thinking = block.thinking
            elif block.type == "text":
                output = block.text
                if (output is None) or (output == ""):
                    output = response.stop_reason
        if track_output_tokens:
            output_tokens = response.usage.output_tokens
            return thinking, output, output_tokens
        else:
            return thinking, output, None

    def generate_responses(self, sentences: List[str], track_output_tokens=False):
        """Generate annotations for a list of sentences.
        Initiate try-except block to handle potential API errors."""
        thinking_list, output_list, output_tokens_list = [], [], []
        for i, sentence in enumerate(sentences):
            print(f"({i}) {sentence}")
            try:
                thinking, output, output_tokens = self.generate_one_response(sentence, track_output_tokens=track_output_tokens)
                thinking_list.append(thinking)
                output_list.append(output)
                output_tokens_list.append(output_tokens)
            except Exception as e:
                print(f"Error occurred while processing sentence: {sentence} with index {i}")
                print(f"Error details: {e}")
                thinking_list.append(None)
                output_list.append(None)
                output_tokens_list.append(None)
        return thinking_list, output_list, output_tokens_list

def task_pipeline(input_csv_path: str, output_csv_path: str, metadata_path: str, api_key: str,
                  model_name: str, system_message: str, column_name="sentence", track_output_tokens=False):
    """ Input a path to a CSV file containing sentences, and output the same csv file with annotations."""
    df = pd.read_csv(input_csv_path)
    sentences = df[column_name].tolist()
    print(f"Number of sentences to annotate: {len(sentences)}")
    print("Starting annotation...")
    annotator = ClaudeAnnotate(api_key, model_name, system_message)
    try:
        thinking_list, output_list, output_tokens_list = annotator.generate_responses(sentences, track_output_tokens)
    except Exception as e:
        print(f"An error occurred during the annotation process: {e}")
        return
    df["thinking"] = thinking_list
    df["output"] = output_list
    df["output_tokens_count"] = output_tokens_list
    df.to_csv(output_csv_path, index=False)
    print(f"Annotations saved to {output_csv_path}")
    meta_data = {"input":input_csv_path,
                 "output":output_csv_path,
                 "model":model_name,
                 "system_message":system_message}
    with open(metadata_path, 'w') as file:
        json.dump(meta_data, file)
