#!/usr/bin/env python3

"""
generate_sinplu.py
(updated from generate.py)

This script generate sentence segments that manipulate the singularity of the nouns and the plurality of the corresponding verbs.
It generates a dataset for sentence evaluation.

Date: 2026-01-12
Date: 2026-01-28 Add random patterns.
"""
import json
import os
import random
import re
import pandas as pd
from typing import List

# load the data
with open("ingredient/singularity.json","r") as file:
    data = json.load(file)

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

class generate():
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
        

if __name__ == "__main__":
    # Items that can be iterated: Topic, depth, pattern, cutoff verb
    results = []
    # Iterate over all these topics and store the results in json.
    for topic in range(0,100):
        sentence_list = data[topic]
        for depth in range(1,11):
            sentences = sentence_list[:depth+1]
            for critical_vb_pos in range(0, depth+1):
                for pattern_idx in range(0,3):
                    pattern, pattern_name = generate_pattern(pattern_idx)
                    g = generate(topic=topic, sent_list=sentence_list, depth=depth, pattern=pattern, pattern_name=pattern_name, critical_vb_pos=critical_vb_pos)
                    result = g.forward()
                    results.append(result)
    
    with open("singular_plural_agreement/singular_plural_manipulations.json","w") as file:
        json.dump(results, file)
    
    df = pd.DataFrame(results)
    df = df[["topic","depth","pattern","sentence","critical_vb_pos","preamble","correct","incorrect"]]
    df.to_csv("singular_plural_agreement/singular_plural_manipulations.csv")
                    
    

