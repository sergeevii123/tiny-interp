"""TODO 3 — sparse autoencoder on the residual stream.

Train an SAE (d -> 4d -> d, ReLU + L1 sparsity) on blocks.1 activations at
the '=' position, then interpret features: correlate each feature's
activation with known variables (a, b, a+b, a-b mod P).
"""
import torch
import torch.nn as nn


class SAE(nn.Module):
    def __init__(self, d, m=None):
        super().__init__()
        m = m or 4 * d
        self.enc = nn.Linear(d, m)
        self.dec = nn.Linear(m, d, bias=False)
        self.b_dec = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        f = torch.relu(self.enc(x))
        return self.dec(f) + self.b_dec, f


def collect_resid(model, pairs, n=4000, batch=512):
    # TODO: reuse hooks.Capture to gather blocks.1 activations at the '='
    # position over n examples. Returns (n, d).
    raise NotImplementedError("TODO 3: collect residual-stream activations")


def train_sae(sae, acts):
    # TODO: training loop — loss = MSE(reconstruction) + l1 * mean(|f|).
    # Watch two numbers: reconstruction MSE (should fall) and mean active
    # features per example (should stay small, ~5-20).
    raise NotImplementedError("TODO 3: SAE training loop")


def interpret(sae, acts, labels):
    # TODO: for each feature, correlate its activation with a, b, (a+b) % P,
    # (a-b) % P. The grokking literature says modular addition lives in
    # Fourier features — do you see sin/cos-like features, or something else?
    raise NotImplementedError("TODO 3: feature interpretation")


def main():
    # TODO: load ckpt.pt, collect, train, interpret.
    raise NotImplementedError("TODO 3: wire up main()")


if __name__ == "__main__":
    main()
