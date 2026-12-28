"""Train the toy transformer on modular addition. Actually runs — this is
the one implemented script; probes / patching / SAE / steering are TODOs."""
import argparse
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

from data import P, split_pairs, make_batch
from model import TinyAdd


def accuracy(model, pairs, n=2000, batch=512):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i in range(0, n, batch):
            ids, ans = make_batch(min(batch, n - i), pairs)
            pred = model(ids)[:, 3].argmax(-1)
            correct += (pred == ans).sum().item()
            total += len(ans)
    model.train()
    return correct / total


def train(model, train_pairs, test_pairs, steps=2000, batch=512, lr=3e-3, wd=0.0,
          log_every=200, seed=0, accuracy_history=None):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for step in range(1, steps + 1):
        ids, ans = make_batch(batch, train_pairs)
        loss = F.cross_entropy(model(ids)[:, 3], ans)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == 1 or step == steps:
            train_acc = accuracy(model, train_pairs)
            test_acc = accuracy(model, test_pairs)
            print(f"step {step:5d}  loss {loss.item():.4f}  "
                  f"train acc: {train_acc:.3f}  "
                  f"test acc: {test_acc:.3f}")
            if accuracy_history is not None:
                accuracy_history.append((step, train_acc, test_acc))
    return model


def plot_accuracy(history, path):
    from matplotlib.figure import Figure

    steps, train_accs, test_accs = zip(*history)
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    ax.plot(steps, train_accs, marker=".", label="Train")
    ax.plot(steps, test_accs, marker=".", label="Test")
    ax.set(xlabel="Training step", ylabel="Accuracy", ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="ckpt.pt")
    ap.add_argument("--layers", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train_pairs, test_pairs = split_pairs(args.train_frac, args.seed)
    model = TinyAdd(P=P, d=args.d, layers=args.layers)
    print("params:", sum(p.numel() for p in model.parameters()))
    t0 = time.time()
    accuracy_history = []
    train(model, train_pairs, test_pairs, steps=args.steps, batch=args.batch,
          lr=args.lr, wd=args.wd, seed=args.seed, accuracy_history=accuracy_history)
    print(f"train acc: {accuracy(model, train_pairs):.3f}  "
          f"test acc: {accuracy(model, test_pairs):.3f}  "
          f"({time.time() - t0:.0f}s)")
    torch.save(
        {"state": model.state_dict(), "P": P, "d": args.d,
         "seed": args.seed, "train_frac": args.train_frac},
        args.out,
    )
    print("saved", args.out)
    plot_path = Path(args.out).with_suffix(".accuracy.png")
    plot_accuracy(accuracy_history, plot_path)
    print("saved", plot_path)


if __name__ == "__main__":
    main()
