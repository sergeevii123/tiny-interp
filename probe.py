"""TODO 1 — linear probes: where is a+b computed?

Question: which layer's residual stream first carries the answer (a+b) % P,
and does it carry a and b separately first?
"""
import torch

from data import P, make_batch
from hooks import Capture


def collect(model, pairs, n=2000, batch=512):
    """Residual-stream activations at the '=' position + labels.
    Returns {layer: (n, d) tensor}, labels (n, 3): a, b, (a+b) % P."""
    acts, labels = {}, []
    with torch.no_grad():
        for i in range(0, n, batch):
            ids, _ = make_batch(min(batch, n - i), pairs)
            with Capture(model) as cap:
                model(ids)
            for k, v in cap.items():
                if k.startswith("blocks.") and "." not in k[7:]:
                    acts.setdefault(k, []).append(v[:, 3])
            labels.append(torch.stack([ids[:, 0], ids[:, 2],
                                       (ids[:, 0] + ids[:, 2]) % P], dim=1))
    return {k: torch.cat(v) for k, v in acts.items()}, torch.cat(labels)


def fit_probe(acts, labels):
    # TODO: one nn.Linear per layer, trained with CE to predict (a+b) % P
    # from acts; also probe for a and for b. Report accuracy per layer.
    # Expect: early layer ~ chance (1/113), later layer high. If a probe
    # reads the answer at layer 0, something is leaking — check the mask.
    raise NotImplementedError("TODO 1: fit a linear probe per layer")


def main():
    # TODO: load ckpt.pt, collect activations, fit probes, print per-layer
    # accuracy for a, b, and (a+b) % P.
    raise NotImplementedError("TODO 1: wire up main()")


if __name__ == "__main__":
    main()
