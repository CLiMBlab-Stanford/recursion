#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Get the probability of a sentence from a language model.
"""
import types
import pandas as pd
from minicons import scorer

# use sequence_score with different reduction options: 
# Sequence Surprisal - lambda x: -x.sum(0).item()
# Sequence Log-probability - lambda x: x.sum(0).item()
# Sequence Surprisal, normalized by number of tokens - lambda x: -x.mean(0).item()
# Sequence Log-probability, normalized by number of tokens - lambda x: x.mean(0).item()
# and so on...

def initiate_model(model_name: str):
    ilm_model = scorer.IncrementalLMScorer(model_name, 'cpu')
    return ilm_model

def generate_prob(input_file: str, output_file: str, sentence_column: str, llm, metric: str):
    df = pd.read_csv(input_file)
    print('Data loaded.')
    sentences = df[sentence_column].tolist()
    print('There are {} sentences.'.format(len(sentences)))
    assert metric in ['unnormed-surprisal','normed-surprisal', 'unnormed-logprob','normed-logprob'], f'Unknown metric: {metric}'
    print('Start scoring...')
    metric_dict = {'unnormed-surprisal': lambda x: -x.sum(0).item(),
                   'normed-surprisal': lambda x: -x.mean(0).item(),
                    'unnormed-logprob': lambda x: x.sum(0).item(),
                    'normed-logprob': lambda x: x.mean(0).item()}
    output = llm.sequence_score(sentences, reduction=metric_dict[metric])
    df[sentence_column + "_" + metric] = output
    df.to_csv(output_file, index=False)
    print('Output saved.')
    return

def generate_prob_of_sentence(sentence: str, llm, metric: str):
    assert metric in ['unnormed-surprisal','normed-surprisal', 'unnormed-logprob','normed-logprob'], f'Unknown metric: {metric}'
    print('Start scoring...')
    metric_dict = {'unnormed-surprisal': lambda x: -x.sum(0).item(),
                   'normed-surprisal': lambda x: -x.mean(0).item(),
                    'unnormed-logprob': lambda x: x.sum(0).item(),
                    'normed-logprob': lambda x: x.mean(0).item()}
    output = llm.sequence_score(sentence, reduction=metric_dict[metric])
    print(f'The {metric} of the sentence is: {output}')
    return output

if __name__ == '__main__':
    # Get SLOR: unnormalized log-probability
    input_file = "../dataset/semantic_swap_vs_original_validation.csv"
    output_file = "../dataset/semantic_swap_vs_original_validation.csv"
    sentence_column = "original_sentence"
    model_name= "facebook/opt-1.3b"
    llm = initiate_model(model_name)
    metric = "normed-surprisal"
    generate_prob(input_file, output_file, sentence_column, llm, metric)