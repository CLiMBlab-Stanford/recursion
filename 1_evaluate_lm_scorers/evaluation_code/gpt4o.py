import argparse
import json
import pandas as pd
from openai import OpenAI

parser = argparse.ArgumentParser()
parser.add_argument("-k", "--api_key", type=str, required=True, help="OpenAI API key")
parser.add_argument("-m", "--model", type=str, default="gpt-4o", help="model to use for inference")
parser.add_argument("-p", "--prompt", type=str, required=True, help="prompt file path to feed the language model (prompt should be stored in a txt file)")
parser.add_argument("-n", "--prompt_name", type=str, default="", help="prompting method to store the data")
parser.add_argument("-t", "--temperature", type=float,  default=0.0, help="temperature for sampling")
parser.add_argument("-i", "--input_file_path", type=str, required=True, help="input file path to read the data, currently only cover csv file")
parser.add_argument("-c", "--column_name", type=str, required=True, help="column name in the csv file to feed the language model")
parser.add_argument("-o", "--output_file_path", type=str, required=True, help="output file path to store the data")
args = parser.parse_args()

client = OpenAI(api_key=args.api_key)

with open(args.prompt, "r") as f:
    prompt = f.read()

def get_single_response(sys_content=prompt, user_content="", model=args.model, temperature=args.temperature):
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", 
                "content": sys_content},
                {"role": "user",
                "content": user_content
                }
            ],
            temperature=temperature
        )
        message = completion.choices[0].message.content
        if message not in ["True","False"]:
            n_iter += 1
            get_single_response(sys_content=prompt, user_content="", model=args.model, temperature=args.temperature)
        else:
            return message
    
    except Exception as e:
        print("Error during annotation", e)
        return None
    
def get_responses(input_file_path=args.input_file_path, column_name=args.column_name, output_file_path=args.output_file_path):
    df = pd.read_csv(input_file_path)
    annotation = []
    iteration = []
    for sent in df[column_name]:
        assert type(sent) == str
        n_iter=1
        annot = get_single_response(user_content=sent)
        annotation.append(annot)
        iteration.append(n_iter)
    colname = args.model + "_" + args.prompt_name
    df[colname] = annotation
    df["iteration"] = iteration
    df.to_csv(output_file_path, index=False)
    return df




if __name__ == "__main__":
    get_responses()
    args_dict = vars(args)
    with open(str(args.output_file_path)+".json", 'w') as f:
        json.dump(args_dict, f, indent = 2)
