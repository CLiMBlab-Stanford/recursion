#!/usr/bin/env python3
"""
rawdata.py
This script generate raw lists of sentences from GPT-4o.
The next downstream file is generate.py that generates sentences with a specified number of relative clauses.
"""

import argparse
import json
import os
from openai import OpenAI

# VARIABLES from the terminal
parser = argparse.ArgumentParser(description="Generate raw data from GPT-4o.")
parser.add_argument("-k", "--api_key", type=str, required=True, help="OpenAI API key")
parser.add_argument("-m", "--model", type=str, default="gpt-4o", help="model to use for inference")
parser.add_argument("-p", "--prompt", type=str, required=True, help="prompt file path to feed the language model (prompt should be stored in a txt file)")
parser.add_argument("-t", "--temperature", type=float,  default=0.1, help="temperature for sampling")
parser.add_argument("-n","--num_themes", type=int, default=10, help="Number of themes or sets of data to generate.")
parser.add_argument("-o", "--output_file_path", type=str, required=True, help="output file path to store the data")
parser.add_argument("-l", "--list_of_themes", type=str, required=True, help="input file path to read the list of themes; should be stored in a json file.")
args = parser.parse_args()

# GPT setup
client = OpenAI(api_key=args.api_key)

# Prepare the prompt
with open(args.prompt, "r") as f: # txt.file
    prompt = f.read()

with open(args.list_of_themes, "r") as f: # json.file
    theme_list = json.load(f)

def gpt_wrapper(prompt, theme_list, theme_index, model=args.model, temperature=args.temperature):
    
    user_content = f"Now generate 11 sentences that follow the theme of '{theme_list[theme_index]}'. Output:"
    
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", 
                "content": prompt},
                {"role": "user",
                "content": user_content
                }
            ],
            temperature=temperature
        )
        
        return completion.choices[0].message.content
    
    except Exception as e:
        print("Error during generation", e)
        return None

# Prepare the output in a function.

def generate_raw_data(output_path = args.output_file_path):

    outputs = list()
    num_themes = args.num_themes
    assert len(theme_list) >= num_themes, "The number of themes is less than the number of themes to be generated."

    for i in range(num_themes):
        output = gpt_wrapper(prompt, theme_list, i)
        outputs.append(output)

    # File output: a dictionary with theme as keys and a list of dictionary sentences as values.
    # store the outputs dict in a json file
    with open(output_path, "w") as f:
        json.dump(outputs, f, indent=4)
    print(f"The generated data has been stored in {output_path}.")
    return 


if __name__ == "__main__":
    generate_raw_data()