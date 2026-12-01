"""
This script generates sentences with singular and plural subjects and verbs manipulations.

Date: 2026-01-12
"""
# load the modules
import json
import os
import re
import spacy
import sys
import inflect
import lemminflect
from lemminflect import getLemma, getInflection

# load the models
nlp = spacy.load("en_core_web_sm")
noun_inflect = inflect.engine()

# parameters
output_json = True

# functions
def noun_singular_plural(noun):
    doc = nlp(noun)
    lemma = doc[0].lemma_
    singular = lemma
    plural = noun_inflect.plural(lemma)
    return singular, plural

def verb_singular_plural(verb):
    # 1) force VERB lemma (avoids "worried"→ADJ issues)
    lemmas = getLemma(verb, upos="VERB")
    if not lemmas:
        return None  # unknown word
    lemma = lemmas[0]
    
    # 2) reinflect to present
    # VBP = present (non-3sg): "I/you/we/they walk"
    # VBZ = present 3sg: "he/she/it walks"
    vbp = getInflection(lemma, tag="VBP")
    vbz = getInflection(lemma, tag="VBZ")

    # fallback: VB if VBP missing (rare)
    if not vbp:
        vbp = getInflection(lemma, tag="VB")
    return vbz[0],vbp[0]

# for each dictionary, add "sub-sg", "sub-pl", "verb-sg", "verb-pl".
with open("ingredient/transitive_sentences_formatted.json", "r") as f:
    data = json.load(f)

for topic in data:
    for sentence in topic:
        sub = sentence["sub"]
        det, noun = sub.split(" ")[0], sub.split(" ")[1:]
        if len(noun) > 1:
            pream = " ".join(noun[:-1])
            noun = noun[-1]
        else:
            pream = ""
            noun = noun[0]
        n_sg, n_pl = noun_singular_plural(noun)
        if pream == "":
            sentence["sub-sg"] = det + " " + n_sg
            sentence["sub-pl"] = det + " " + n_pl
        else:
            sentence["sub-sg"] = det + " " + pream + " " + n_sg
            sentence["sub-pl"] = det + " " + pream + " " + n_pl

        vb = sentence["vb"].split(" ")
        if len(vb) > 1:
            verb = vb[0]
            affix = " ".join(vb[1:])
        else:
            verb = vb[0]
            affix = ""
        vb_sg, vb_pl = verb_singular_plural(verb)
        if affix == "":
            sentence["verb-sg"] = vb_sg
            sentence["verb-pl"] = vb_pl
        else:
            sentence["verb-sg"] = vb_sg + " " + affix 
            sentence["verb-pl"] = vb_pl + " " + affix 

if output_json:
    with open("ingredient/singularity.json", "w") as new_file:
        json.dump(data, new_file, indent=2)
        sys.stdout.write('Newly converted data ready in ingredient/singularity.json.')