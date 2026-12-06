"""Smoke-run: shapes, data flow, hooks. No full training."""
import torch

from data import split_pairs, make_batch, show
from hooks import Capture, list_points
from model import TinyAdd
from train import train, accuracy

torch.manual_seed(0)
train_pairs, test_pairs = split_pairs(0.7, 0)
ids, ans = make_batch(4, train_pairs)
show(ids)
m = TinyAdd()
print("params:", sum(p.numel() for p in m.parameters()))
with Capture(m) as cap:
    logits = m(ids)
print("ids:", tuple(ids.shape), "logits:", tuple(logits.shape))
for k, v in cap.items():
    print(f"  {k}: {tuple(v.shape)}")
list_points(m)
train(m, train_pairs, steps=20, batch=64, log_every=10)
print("20-step train acc:", round(accuracy(m, train_pairs, n=512), 3))
print("smoke OK — model + hooks run; probes/patching/SAE/steering are TODOs")
