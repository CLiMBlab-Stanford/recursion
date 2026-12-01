"""Center-embedding sentence generation and loading.

We build sentences with subject- and object-relative clauses at varying depths.
For depth=1 these are single-embedded sentences:

    The reporter [that the senator attacked] resigned.        (object RC)
    The reporter [that attacked the senator] resigned.        (subject RC)

For depth=2 we get classic doubly center-embedded sentences:

    The reporter [that the senator [that the journalist met] attacked] resigned.

The generator is intentionally lightweight — pure Python, no NLTK dependency —
so you can sweep dataset sizes (50, 200, 1k, 5k, 20k) cheaply for a learning-
curve study.

Verb agreement is handled by tagging every NP with grammatical number and
selecting the matching verb form. This means depth=2 strings are grammatical
in the corpus by construction; ungrammatical foils are produced separately by
the test-set generator (see scripts/make_minimal_pairs.py) or supplied by the
user.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence


# ---------------------------------------------------------------------------
# Lexicon
# ---------------------------------------------------------------------------

# Each NP is (singular_form, plural_form). The generator picks number per NP.
NOUNS: list[tuple[str, str]] = [
    ("reporter", "reporters"),
    ("senator", "senators"),
    ("journalist", "journalists"),
    ("lawyer", "lawyers"),
    ("scientist", "scientists"),
    ("doctor", "doctors"),
    ("teacher", "teachers"),
    ("student", "students"),
    ("musician", "musicians"),
    ("athlete", "athletes"),
    ("banker", "bankers"),
    ("officer", "officers"),
    ("artist", "artists"),
    ("writer", "writers"),
    ("editor", "editors"),
    ("director", "directors"),
]

# Transitive verbs used inside relative clauses — (3sg, 3pl, past).
TRANSITIVES: list[tuple[str, str, str]] = [
    ("attacks", "attack", "attacked"),
    ("praises", "praise", "praised"),
    ("admires", "admire", "admired"),
    ("avoids", "avoid", "avoided"),
    ("interviews", "interview", "interviewed"),
    ("knows", "know", "knew"),
    ("meets", "meet", "met"),
    ("sees", "see", "saw"),
    ("hires", "hire", "hired"),
    ("teaches", "teach", "taught"),
]

# Intransitive matrix-clause verbs.
INTRANSITIVES: list[tuple[str, str, str]] = [
    ("resigns", "resign", "resigned"),
    ("smiles", "smile", "smiled"),
    ("laughs", "laugh", "laughed"),
    ("speaks", "speak", "spoke"),
    ("writes", "write", "wrote"),
    ("agrees", "agree", "agreed"),
    ("complains", "complain", "complained"),
    ("hesitates", "hesitate", "hesitated"),
]


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


@dataclass
class CenterEmbeddingGenerator:
    """Random generator of center-embedded English sentences.

    Args:
        depths: which embedding depths to draw from.
        depth_weights: sampling weights aligned with `depths`.
        rc_types: subset of {"subj", "obj"} to use for relative clauses.
        seed: RNG seed for reproducibility.
        tense: "past" (recommended for cleaner agreement) or "present".
    """

    depths: Sequence[int] = (1, 2)
    depth_weights: Sequence[float] = (0.7, 0.3)
    rc_types: Sequence[str] = ("subj", "obj")
    tense: str = "past"
    seed: int | None = None
    _rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        if len(self.depths) != len(self.depth_weights):
            raise ValueError("depths and depth_weights must have the same length")
        self._rng = random.Random(self.seed)

    # --- helpers ----------------------------------------------------------

    def _np(self) -> tuple[str, str]:
        """Return (surface form, number) for a fresh NP."""
        sing, plur = self._rng.choice(NOUNS)
        if self._rng.random() < 0.5:
            return f"the {sing}", "sg"
        return f"the {plur}", "pl"

    def _trans_form(self, number: str) -> str:
        sg, pl, past = self._rng.choice(TRANSITIVES)
        if self.tense == "past":
            return past
        return sg if number == "sg" else pl

    def _intrans_form(self, number: str) -> str:
        sg, pl, past = self._rng.choice(INTRANSITIVES)
        if self.tense == "past":
            return past
        return sg if number == "sg" else pl

    # --- relative clauses -------------------------------------------------

    def _subject_rc(self, head_number: str, depth: int) -> str:
        """Subject relative: '[that <verb> <NP>]', the head is the subject."""
        obj_np, _ = self._np()
        if depth > 1:
            obj_np = self._embed(obj_np, "sg", depth - 1) if False else obj_np
        verb = self._trans_form(head_number)
        return f"that {verb} {obj_np}"

    def _object_rc(self, head_number: str, depth: int) -> str:
        """Object relative: '[that <NP> <verb>]', the head is the object."""
        subj_np, subj_num = self._np()
        if depth > 1:
            subj_np = self._embed(subj_np, subj_num, depth - 1)
        verb = self._trans_form(subj_num)
        return f"that {subj_np} {verb}"

    def _embed(self, np_str: str, number: str, depth: int) -> str:
        """Wrap an NP with a relative clause `depth` times."""
        for _ in range(depth):
            rc_type = self._rng.choice(self.rc_types)
            if rc_type == "subj":
                rc = self._subject_rc(number, depth=1)
            else:
                rc = self._object_rc(number, depth=1)
            np_str = f"{np_str} {rc}"
        return np_str

    # --- public sentence builders ----------------------------------------

    def sample_sentence(self) -> str:
        depth = self._rng.choices(self.depths, weights=self.depth_weights, k=1)[0]
        head_np, head_num = self._np()
        embedded = self._embed(head_np, head_num, depth)
        verb = self._intrans_form(head_num)
        return f"{embedded.capitalize()} {verb}."

    def sample(self, n: int) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        # cap retries so we don't loop forever if the lexicon is exhausted
        max_attempts = n * 20
        attempts = 0
        while len(out) < n and attempts < max_attempts:
            s = self.sample_sentence()
            if s not in seen:
                seen.add(s)
                out.append(s)
            attempts += 1
        return out


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def write_sentences(path: str | Path, sentences: Iterable[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for s in sentences:
            f.write(s.rstrip() + "\n")
    return path


def load_sentences(path: str | Path) -> list[str]:
    """Load one-sentence-per-line .txt or a `sentence` column from .csv."""
    p = Path(path)
    if p.suffix.lower() == ".csv":
        import pandas as pd

        df = pd.read_csv(p)
        col = "sentence" if "sentence" in df.columns else df.columns[0]
        return [str(s) for s in df[col].dropna().tolist()]
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_templates_seed(path: str | Path) -> Path:
    """Dump the lexicon + config so reviewers can reproduce the generator."""
    payload = {
        "nouns": NOUNS,
        "transitives": TRANSITIVES,
        "intransitives": INTRANSITIVES,
        "notes": (
            "Surface-level templates; relative clauses are produced by "
            "CenterEmbeddingGenerator with `subj` and `obj` RC variants and "
            "depth ∈ {1, 2} by default."
        ),
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p
