#!/usr/bin/env python3
"""
generate_sinplu.py
(updated from generate.py)

This script generate sentence segments that manipulate the singularity 
of the nouns and the plurality of the corresponding verbs.
It generates a dataset for sentence evaluation.
"""
import json
import os
import random
import re
import pandas as pd
from typing import List

# load the data & references
with open("ingredient/singularity.json","r") as file:
    data = json.load(file)

ref = pd.read_csv("ingredient/final_test_dataset.csv")
ref_sents = ref["sentence"].tolist()

# during generation, determine the singular/plural patterns.
def generate_pattern(idx):
    assert isinstance(idx, int), "idx must be an integer."
    assert idx in [0,1,2], "idx must be one of 0, 1, 2."
    pattern_names=["sing_control","plu_control","random"]
    if idx <= 1:
        patterns = [['s','s','s','s','s','s','s','s','s','s','s'],
        ['p','p','p','p','p','p','p','p','p','p','p']]
        pattern = patterns[idx]
    else:
        pattern = random.choices(['s','p'], weights=[50, 50], k=11)
    pattern_name = pattern_names[idx]
    return pattern, pattern_name
SingState2Counterpart = {"s":"verb-pl","p":"verb-sg"}


# generate sentences as usual. pick up the critical verb. make the cut. select the other counterpart.

class Generate():
    def __init__(self, topic, sent_list, depth, pattern, pattern_name, critical_vb_pos):
        self.sentences = sent_list
        self.depth = depth
        self.pattern = pattern
        self.critical_vb_pos = critical_vb_pos
        self.result = {}
        self.result["topic"] = topic
        self.result["depth"] = depth
        self.result["pattern"] = pattern_name
        self.result["critical_vb_pos"] = critical_vb_pos


    def generate_rc(self, layer=1):
        sent = self.sentences[layer]
        sing_state = self.pattern[layer]
        if sing_state == "s":
            sub = sent["sub-sg"]
            vb = sent["verb-sg"]
        else:
            sub = sent["sub-pl"]
            vb = sent["verb-pl"]
        if layer == self.critical_vb_pos:
            self.result["correct"] = vb
            self.result["incorrect"] = sent[SingState2Counterpart[sing_state]]
        if layer < self.depth:
            return "that " + sub + " " + self.generate_rc(layer+1) + vb + " "
        elif layer == self.depth:
            return "that " + sub + " " + vb + " "

    def generate_sent(self):
        sent = self.sentences[0]
        sing_state = self.pattern[0]
        if sing_state == "s":
            sub = sent["sub-sg"]
            vb = sent["verb-sg"]
        else:
            sub = sent["sub-pl"]
            vb = sent["verb-pl"]
        if self.critical_vb_pos == 0:
            self.result["correct"] = vb
            self.result["incorrect"] = sent[SingState2Counterpart[sing_state]]
        sentence = sub + " " + self.generate_rc(layer=1) + vb + " " + sent["obj"] + "."
        self.result["sentence"] = sentence.capitalize()
        return sentence.capitalize()
    
    def forward(self):
        sentence = self.generate_sent()
        self.result["preamble"] = sentence.split(self.result["correct"], 1)[0]
        return self.result

def count_overlap_chars(s1: str, s2: str) -> int:
    """
    Return the number of matching characters in the longest common prefix
    of two strings.

    Example:
        "The teacher grades"
        "The teacher grade"
        -> 17
    """
    count = 0
    for c1, c2 in zip(s1, s2):
        if c1 == c2:
            count += 1
        else:
            break
    return count

if __name__ == "__main__":
    # Items that can be iterated: Topic, depth, pattern, cutoff verb
    results = []
    # Iterate over all these topics and store the results in json.
    for topic in range(0,100):
        sentence_list = data[topic]
        sentences = sentence_list[4:]
        for depth in range(1,6):
            for critical_vb_pos in range(0, depth+1):
                for pattern_idx in range(0,3):
                    pattern, pattern_name = generate_pattern(pattern_idx)
                    g = Generate(topic=topic, sent_list=sentences, 
                                 depth=depth, pattern=pattern, 
                                 pattern_name=pattern_name,
                                 critical_vb_pos=critical_vb_pos)
                    result = g.forward()
                    results.append(result)

    remaining = []
    for result in results:
        sent = result['sentence']
        has_overlap = False
        if sent not in ref_sents:
            for ref_sent in ref_sents:
                if count_overlap_chars(sent, ref_sent) > 30:
                    has_overlap = True
                    break

            if not has_overlap:
                remaining.append(result)

    print(f'There are {len(remaining)} sentences in the internal test set.')
    df = pd.DataFrame(remaining)
    df = df[["topic","depth","pattern","sentence","critical_vb_pos","preamble","correct","incorrect"]]
    df = df[df['pattern']=='random'].copy()
    df.to_csv("generated_dataset/internal_validation.csv",index=False)
                    
    

