"""TODO 4 — steering vector: shift the model's output, before/after demo.

Recipe: pick two conditions differing in one variable, e.g. pairs where
(a+b) % P is even vs odd (or one residue class vs the rest).
v = mean activation(condition A) - mean activation(condition B) at
blocks.1, position '='. At inference, add alpha * v to the residual
stream and watch predictions move toward condition A.
"""
import torch

from data import P, make_batch
from hooks import Capture


def mean_diff_vector(model, pairs_a, pairs_b, layer=1, pos=3, n=512):
    """Mean residual-stream activation of condition A minus condition B."""
    def mean_act(pairs):
        ids, _ = make_batch(n, pairs)
        with torch.no_grad(), Capture(model, [f"blocks.{layer}"]) as cap:
            model(ids)
        return cap[f"blocks.{layer}"][:, pos].mean(0)

    return mean_act(pairs_a) - mean_act(pairs_b)


def steer_demo(model, vec, layer=1):
    # TODO: register a forward hook on blocks.{layer} that adds alpha * vec
    # to the residual stream at position 3, sweep alpha, and print predictions
    # before vs after on the same batch. Two checks: (1) predictions move
    # toward the steered condition; (2) how large can alpha get before
    # unrelated outputs break?
    raise NotImplementedError("TODO 4: steering demo with an alpha sweep")


def main():
    # TODO: load ckpt.pt, split pairs into even-sum vs odd-sum, build the
    # vector, run the demo.
    raise NotImplementedError("TODO 4: wire up main()")


if __name__ == "__main__":
    main()
