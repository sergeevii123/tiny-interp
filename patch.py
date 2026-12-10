"""TODO 2 — activation patching: which layer/position is causally necessary?

Recipe: clean run (a, b) -> correct c. Corrupted run (a, b') -> c'.
Patch the residual stream at layer L, position t from the corrupted run
into the clean run and measure how much of the correct answer is lost —
or the other direction, patch clean into corrupted and measure recovery.
"""
import random

import torch

from data import P, PLUS, EQ
from hooks import Capture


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
    # TODO: run clean, run corrupted, then run clean again with the residual
    # stream at `layer`, position `pos` overwritten by the corrupted run's
    # activations (forward hook that writes into the output). Sweep layer
    # in {0, 1} x position in {0..3} and report logit_diff recovery:
    #   (patched - corrupted) / (clean - corrupted).
    # Expect: patching late + at '=' kills the answer; patching early or at
    # 'a' does little. That is the causal localisation the probes only hint at.
    raise NotImplementedError("TODO 2: implement the patching sweep")


def main():
    # TODO: load ckpt.pt, build clean/corrupt pairs, sweep layer x position.
    raise NotImplementedError("TODO 2: wire up main()")


if __name__ == "__main__":
    main()
