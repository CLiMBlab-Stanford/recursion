#!/usr/bin/env python3

"""
generate.py

This script generates a sentence with a specified number of relative clauses.
With options of ablating.
"""
import re
from typing import List

class Generate:
    def __init__(self, sent_list):
        # sent_list is a list of dictionaries, each dictionary contains a transitive sentence.
        self.sentence_list = sent_list
    
    def vp_drop(self, drop_layer: int):
        """
        Drop the verb phrase (VP) in the sentence list.
        Args:
            drop_layers (int): The number of layers to drop.
        """
        assert drop_layer < len(self.sentence_list), "The last layer to drop is out of range."
        if drop_layer == 0:
            # If the last layer in the matrix is dropped, we need to set the object to be empty as well.
            self.sentence_list[drop_layer]["vb"] = ""
            self.sentence_list[drop_layer]["obj"] = ""
        else:
            self.sentence_list[drop_layer]["vb"] = ""

    def generate_nested_rc(self, pointer=1, total_depth=3):
        """
        Generate ONLY nested relative clauses. This function does not handle the matrix clause.
        Args:
            pointer (int): Points to the (int+1)th dictionary item in the sentence list to generate RCs.
            total_depth (int): The total number of relative clauses to generate.
        """
        # make sure that the outer most RC starts from the second dictionary in the sent_dict
        assert pointer >= 1
    
        if total_depth == 0:
            return ""
        else:
            if pointer == total_depth:
                return "that " + self.sentence_list[pointer]["sub"] + " " + self.sentence_list[pointer]["vb"] + " "
            else:
                return "that " + self.sentence_list[pointer]["sub"] + " " + self.generate_nested_rc(pointer+1,total_depth) + self.sentence_list[pointer]["vb"] + " "

    def generate_sentence(self, pointer=1, total_depth=3):
        """ 
        Generate a full sentence with nested RCs. This function specifically adds the matrix clause.
        Args:
            pointer (int): Points to the (int+1)th dictionary item in the sentence list to generate RCs.
            total_depth (int): The total number of relative clauses to generate.
        """
        sentence = self.sentence_list[pointer-1]["sub"] + " " + self.generate_nested_rc(pointer,total_depth) + self.sentence_list[pointer-1]["vb"] + " " + self.sentence_list[pointer-1]["obj"] + "."
        
        # capitalize the first letter of the sentence
        sentence = sentence[0].upper() + sentence[1:]

        # turn double spaces into single spaces
        sentence = re.sub(r'\s+', ' ', sentence)
        sentence = re.sub(r'\s\.','.',sentence)
        return sentence


        

if __name__ == "__main__":
    print("test")