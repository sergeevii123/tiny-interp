"""TODO 2 — activation patching: which layer/position is causally necessary?

Recipe: clean run (a, b) -> correct c. Corrupted run (a, b') -> c'.
Patch the residual stream at layer L, position t from the corrupted run
into the clean run and measure how much of the correct answer is lost —
or the other direction, patch clean into corrupted and measure recovery.
"""
import random

import torch

from data import P, PLUS, EQ, make_batch, split_pairs
from hooks import Capture
from model import TinyAdd
from copy import deepcopy as copy

def corrupt(ids, rng=None):
    """Same a, new random b' != b. Returns corrupted ids."""
    rng = rng or random
    out = ids.clone()
    for i in range(len(ids)):
        b2 = rng.randrange(P)
        while b2 == int(ids[i, 2]):
            b2 = rng.randrange(P)
        out[i, 2] = b2
        out[i, 4] = (int(ids[i, 0]) + b2) % P
    return out


def logit_diff(logits, correct, wrong):
    """Mean '=' logit difference for shared or per-example class IDs."""
    rows = torch.arange(len(logits), device=logits.device)
    correct = torch.as_tensor(correct, device=logits.device).flatten()
    wrong = torch.as_tensor(wrong, device=logits.device).flatten()
    return (logits[rows, 3, correct] - logits[rows, 3, wrong]).mean().item()


def patch_run(model, clean_ids, corrupt_ids, layer, pos):
    def hook(module, inputs, output):
        output = output.clone()
        output[:, pos, :] = patch
        return output
    
    clean_logits = model(clean_ids)
    with Capture(model) as cap:
        corrupted_logits = model(corrupt_ids)

    patch = cap[f"blocks.{layer}"][:, pos, :]
    handle = model.blocks[layer].register_forward_hook(hook)
    patched_logits = model(clean_ids)
    handle.remove()

    # - 1 — patched behavior matches clean.
    # - 0 — patched behavior matches corrupted.
    # - 0.5 — halfway between them.
    # if throught patch we get same ans as corrupted - we are successful
    patched = logit_diff(logits= patched_logits, correct=clean_ids[:,-1], wrong=corrupt_ids[:,-1])
    corrupted = logit_diff(logits= corrupted_logits, correct=clean_ids[:,-1], wrong=corrupt_ids[:,-1])
    clean = logit_diff(logits= clean_logits, correct=clean_ids[:,-1], wrong=corrupt_ids[:,-1])
    
    return (patched - corrupted) / (clean - corrupted)


def main():
    
    model = TinyAdd(P=P, d=128)
    model.load_state_dict(torch.load("ckpt.pt")['state'])
    train_pairs, _ = split_pairs(0.7, 0)
    clean_ids, ans = make_batch(10, train_pairs)
    
    corrupted_ids = corrupt(clean_ids)
    # pos token
    # 0   a
    # 1   +
    # 2   b
    # 3   =
    for layer,ln in zip(range(2), ['blocks.0', 'blocks.1']):
        for pos,pn in zip(range(4), ['a','+','b','=']):
            print(f"patching {ln} {pn}",  patch_run(model, clean_ids, corrupted_ids, layer, pos))



if __name__ == "__main__":
    main()
