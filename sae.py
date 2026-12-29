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
    equal_acts = torch.zeros((n,model.d))
    with torch.no_grad():
        for i in range(0, n, batch):
            ids, _ = make_batch(min(batch, n - i), pairs)
            with Capture(model) as cap:
                model(ids)
            equal_acts[i:i+batch,:] = cap['blocks.1'][:, 3, :]
    # print(equal_acts.shape)
    return equal_acts


def train_sae(sae, acts):
    # training loop — loss = MSE(reconstruction) + l1 * mean(|f|).
    # Watch two numbers: reconstruction MSE (should fall) and mean active
    # features per example (should stay small, ~5-20).
    epochs = 30
    batch_size = 256
    l1_coef = 0.03
    opt = torch.optim.AdamW(sae.parameters(), lr=3e-3)
    mse = nn.MSELoss()
    for e in range(epochs):
        mse_total = 0
        active_total = 0
        for i in range(0, acts.shape[0], batch_size):
            opt.zero_grad()
            batch = acts[i:i+batch_size,:]
            reconstruction, features = sae(batch)
            # print(reconstruction)
            recon_mse=mse(reconstruction,batch) 
            loss = recon_mse + l1_coef* features.abs().sum(dim=-1).mean()
            loss.backward()
            opt.step()

            mse_total += recon_mse.item() * len(batch)
            active_total += (features > 0).sum().item()
            
        print(
            f"Epoch {e + 1:02d} | "
            f"reconstruction MSE {mse_total / len(acts):.4f} | "
            f"active features/example {active_total / len(acts):.1f}"
        )


    return sae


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
    acts = collect_resid(model, train_pairs)
    sae = SAE(128)
    sae = train_sae(sae, acts)


if __name__ == "__main__":
    main()
