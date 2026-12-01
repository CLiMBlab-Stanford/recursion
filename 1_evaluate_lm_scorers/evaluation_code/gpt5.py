#!/usr/bin/env python
import argparse
import json
import os
import sys
from openai import OpenAI
from typing import List
import pandas as pd


def stderr(*parts):
    print(" ".join(str(p) for p in parts), file=sys.stderr)

class GPT5Annotate:
    def __init__(self, api_key, model_name, system_message):
        self.client = OpenAI(api_key=api_key)
        self.sentences = None
        self.model_name = model_name
        self.system_message = system_message # Not used right now.

    def generate_one_response(self, user_message):
        """Generate a response from GPT5 series."""
        response = self.client.responses.create(
            model = self.model_name,
            input= [{"role": "system", "content": self.system_message},
                    {"role": "user", "content": "S: " + user_message + "\n Output: "}],
            reasoning = {"effort": "medium",
                         "summary": "detailed"},
            max_output_tokens = 10000, #5000, # the same as Claude, but recommended to be 25000, was once 1024
            truncation = "auto"
            )
        if response.status == "incomplete" and response.incomplete_details.reason == "max_output_tokens":
            stderr(f"Ran out of tokens for sentence {user_message}.")
            if response.output_text:
                stderr(f"Add partial output. \n")
                output = "incomplete " + response.output_text
            else: 
                stderr("Ran out of tokens during reasoning. \n")
                output = None 
        elif response.status == "completed":
            output = response.output_text
        thinking = response.reasoning.summary
        thinking_tokens = response.usage.output_tokens_details.reasoning_tokens
        output_tokens = response.usage.output_tokens - thinking_tokens

        return output, output_tokens, thinking, thinking_tokens


    def generate_responses(self, sentences: List[str]):
        """Generate annotations for a list of sentences.
        Initiate try-except block to handle potential API errors."""
        output_list, output_tokens_list, thinking_list, thinking_tokens_list = [], [], [], []
        for i, sentence in enumerate(sentences):
            try:
                output, output_tokens, thinking, thinking_tokens = self.generate_one_response(sentence)
                output_list.append(output)
                output_tokens_list.append(output_tokens)
                thinking_list.append(thinking)
                thinking_tokens_list.append(thinking_tokens)
            except Exception as e:
                stderr(f"Error occurred while processing sentence: {sentence} with index {i}. \n")
                stderr(f"Error details: {e}. \n")
                thinking_list.append(None)
                output_list.append(None)
                output_tokens_list.append(None)
                thinking_tokens_list.append(None)
        return output_list, output_tokens_list, thinking_list, thinking_tokens_list

def task_pipeline(input_csv_path: str, output_csv_path: str, metadata_path: str, api_key: str, 
                  model_name: str, system_message: str, column_name="sentence"):
    """ Input a path to a CSV file containing sentences, and output the same csv file with annotations."""
    df = pd.read_csv(input_csv_path)
    sentences = df[column_name].tolist()
    stderr(f"Number of sentences to annotate: {len(sentences)}.\n")
    stderr("Starting annotation...\n")   
    annotator = GPT5Annotate(api_key, model_name, system_message)
    try:
        output_list, output_tokens_list, thinking_list, thinking_tokens_list = annotator.generate_responses(sentences)
    except Exception as e:
        stderr(f"An error occurred during the annotation process: {e}.\n")
        return
    df["thinking"] = thinking_list
    df["output"] = output_list
    df["output_tokens_count"] = output_tokens_list
    df["thinking_tokens_count"] = thinking_tokens_list
    df.to_csv(output_csv_path, index=False)
    stderr(f"Annotations saved to {output_csv_path}! Success!")
    meta_data = {"input":input_csv_path, "output":output_csv_path, "model":model_name, "system_message":system_message}
    with open(metadata_path, 'w') as file:
        json.dump(meta_data, file)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parallelize small dataset annotations")
    parser.add_argument("slurm_array_id", type=int, help="Slurm array job ID")
    array_id = parser.parse_args().slurm_array_id
    directory = "..."
    date = "..."
    attempt = "..."
    input_csv_path = f"..."
    column_name = "sentence"
    output_csv_path = f"..."
    metadata_path = f"..."
    api_key = os.environ.get("OPENAI_CLIMB")
    model = "gpt-5"
    prompt_dir = "..."
    with open(prompt_dir, "r") as f:
        system_message = f.read().strip()
        print(f"System message loaded.")
    task_pipeline(input_csv_path, output_csv_path, metadata_path ,api_key, model, system_message,
                  column_name=column_name)
    print("Annotation process completed.")

