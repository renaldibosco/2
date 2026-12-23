"""Okapi BM25, written out so its behaviour is easy to read and test.

score(q, d) = Σ_t idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
idf(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("""a an and are as at be but by for from has have how i if in into is it its of on or our that the their them then there
these they this to was we what when where which who why will with you your do does did can could would should not no yes""".split())


def tokenize(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[\w][\w\-\.]*[\w]|\w", text.lower(), re.UNICODE):
        if w in STOP:
            continue
        out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w)  # a light plural fold
    return out


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: list[Counter] = []
        self.lens: list[int] = []
        self.df: Counter = Counter()

    def add(self, texts: list[str]) -> None:
        for t in texts:
            toks = tokenize(t)
            c = Counter(toks)
            self.docs.append(c)
            self.lens.append(len(toks))
            self.df.update(c.keys())

    @property
    def avgdl(self) -> float:
        return sum(self.lens) / len(self.lens) if self.lens else 0.0

    def idf(self, term: str) -> float:
        n, df = len(self.docs), self.df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        avg = self.avgdl or 1.0
        out = []
        for d, dl in zip(self.docs, self.lens):
            s = 0.0
            for t in q:
                tf = d.get(t, 0)
                if tf:
                    s += self.idf(t) * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / avg))
            out.append(s)
        return out

    def top(self, query: str, k: int) -> list[tuple[int, float]]:
        s = self.scores(query)
        order = sorted(range(len(s)), key=lambda i: -s[i])
        return [(i, s[i]) for i in order[:k] if s[i] > 0]
