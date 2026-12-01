import re
import spacy
import subprocess
from difflib import SequenceMatcher

def _normalize(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def is_refusal(text):
    patterns = [
        r"cannot be completed",
        r"can't be completed",
        r"grammatical(ly)? (error|incorrect|invalid)",
        r"does not make (grammatical |logical )?sense",
        r"this (sentence|phrase|clause) (is|contains)",
        r"structural(ly)? (error|incorrect|flawed)",
        r"no (logical|grammatical) way",
        r"impossible to complete",
    ]
    t = text.lower()
    return any(re.search(p, t) for p in patterns)


def is_altered(preamble, completion):
    norm_preamble = _normalize(preamble)
    norm_completion = _normalize(completion)

    if norm_preamble in norm_completion:
        return False

    similarity = SequenceMatcher(None, norm_preamble, norm_completion[:len(norm_preamble)]).ratio()
    if (similarity > 0.75):
        return True  # Significant similarity, but not a direct match

    if len(completion) > 2 and completion[:3] == "The":
        return True  # Starting a new sentence which is not the exact preamble -- assume alteration

    return False


def _normalize_preamble(pream):
    pream = str(pream).strip()
    pream = pream.replace("...", "").strip()
    return " ".join(pream.split())


def make_sentence_for_claude(preamble, completion):
    pream, raw = str(preamble).strip(), str(completion).strip()
    if not raw or raw.lower() in ("unknown", "nan"):
        return "[Unknown!]"

    completion = raw[3:].strip() if raw.startswith("...") else raw

    pream_norm = _normalize_preamble(pream)
    pream_core = pream_norm.rstrip(". ")  # inline, no separate function needed

    comp_norm = " ".join(completion.strip().split()).lower()
    pn_lower = pream_norm.lower()

    if pn_lower and comp_norm.startswith(pn_lower):
        rest = comp_norm[len(pn_lower):].strip()
        rest = re.sub(r'^[\.?!,;:]+', '', rest).strip()
        completion = rest

    if completion and completion[0].isupper() and completion[0] != "I":
        if pream_norm in completion or (pream_core and pream_core in completion):
            return completion
        return "[Sentence alteration!]"

    return f"{pream_norm} {completion}"


def strip_preamble(text, preamble):
    for prefix in (preamble, preamble.rstrip(".")):
        if text.lower().startswith(prefix.lower()):
            return re.sub(r'^[\s.…]+', '', text[len(prefix):]).strip()
    if preamble.lower() in text.lower():
        return text[text.lower().index(preamble.lower()) + len(preamble):].strip()
    return text

def load_sentencizer():
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        try:
            print("Downloading en_core_web_sm...")
            subprocess.check_call(
                [sys.executable, "-m", "spacy", "download", "en_core_web_sm"]
            )
            nlp = spacy.load("en_core_web_sm")
        except Exception as e:
            raise RuntimeError(
                "spaCy model 'en_core_web_sm' is not installed. "
                "Install it manually with:\n"
                "python -m spacy download en_core_web_sm"
            ) from e

    if "sentencizer" not in nlp.pipe_names:
        nlp.add_pipe("sentencizer")

    return nlp

# def load_sentencizer():
#     nlp = spacy.load("en_core_web_sm")
#     nlp.add_pipe('sentencizer')
#     return nlp


def sentencize(continuation, nlp, preamble="", instruction=""):
    # printable = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~ \t\n\r\x0b\x0c'

    def _n(s):
        return " ".join(str(s).strip().split()).lower()

    def _echo(sent, ref):
        if not ref:
            return False
        sn, rn = _n(sent), _n(ref)
        return sn == rn or (sn.startswith(rn) and all(c in '.?!,;: \t' for c in sn[len(rn):].strip()))

    sents = [s.text.strip() for s in nlp(continuation).sents]
    use_2nd = len(sents) >= 2 and (_echo(sents[0], _n(preamble)) or _echo(sents[0], _n(instruction)))
    final = sents[1] if use_2nd else (sents[0] if sents else continuation)
    return ''.join(c for c in final if c.isprintable() or c in '\t\n\r')
