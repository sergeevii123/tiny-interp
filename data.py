"""Modular addition (mod P). The grokking task: [a, +, b, =] -> (a+b) % P.

The train/test split keeps (a, b) and (b, a) together.
"""
import random

import torch

P = 113
PLUS, EQ = P, P + 1
VOCAB = P + 2
TOK = {**{d: str(d) for d in range(P)}, PLUS: "+", EQ: "="}


def all_pairs():
    return [(a, b) for a in range(P) for b in range(P)]


def split_pairs(train_frac=0.7, seed=0):
    pairs = [(a, b) for a, b in all_pairs() if a <= b]
    random.Random(seed).shuffle(pairs)
    n = int(len(pairs) * train_frac)
    train, test = pairs[:n], pairs[n:]
    return (
        train + [(b, a) for a, b in train if a != b],
        test + [(b, a) for a, b in test if a != b],
    )


def make_batch(n, pairs, rng=None):
    rng = rng or random
    sel = [rng.choice(pairs) for _ in range(n)]
    ids = torch.zeros(n, 5, dtype=torch.long)
    ans = torch.zeros(n, dtype=torch.long)
    for i, (a, b) in enumerate(sel):
        ids[i] = torch.tensor([a, PLUS, b, EQ, (a + b) % P])
        ans[i] = (a + b) % P
    return ids, ans


def show(ids, n=3):
    for row in ids[:n]:
        print(" ".join(TOK[int(x)] for x in row))
