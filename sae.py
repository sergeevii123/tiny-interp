"""TODO 3 — sparse autoencoder on the residual stream.

Train an SAE (d -> 4d -> d, ReLU + L1 sparsity) on blocks.1 activations at
the '=' position, then interpret features: correlate each feature's
activation with known variables (a, b, a+b, a-b mod P).
"""
import torch
import torch.nn as nn
from hooks import Capture
from model import TinyAdd
from data import P, all_pairs, make_batch, split_pairs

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
    equal_acts = torch.zeros((n,128))
    with torch.no_grad():
        for i in range(0, n, batch):
            ids, _ = make_batch(min(batch, n - i), pairs)
            with Capture(model) as cap:
                model(ids)
            equal_acts[i:i+batch,:] = cap['blocks.1'][:, 3, :]
    print(equal_acts)
    return equal_acts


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
    model = TinyAdd(P=P, d=128)
    model.load_state_dict(torch.load("ckpt.pt")['state'])
    train_pairs, test_pairs = split_pairs(0.7, 0)
    collect_resid(model, train_pairs)


if __name__ == "__main__":
    main()
