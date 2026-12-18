"""Smoke-run: shapes, data flow, hooks. No full training."""
import torch

from data import P, VOCAB, split_pairs, make_batch, show
from hooks import Capture, list_points
from model import TinyAdd
from patch import logit_diff
from train import train, accuracy

torch.manual_seed(0)
train_pairs, test_pairs = split_pairs(0.7, 0)
train_set = set(train_pairs)
assert all((b, a) not in train_set for a, b in test_pairs)
ids, ans = make_batch(4, train_pairs)
show(ids)
m = TinyAdd()
print("params:", sum(p.numel() for p in m.parameters()))
with torch.no_grad(), Capture(m) as cap:
    logits = m(ids)
assert ids.shape == (4, 5)
assert logits.shape == (4, 5, VOCAB)
assert len(cap) == 3 * len(m.blocks)
print("ids:", tuple(ids.shape), "logits:", tuple(logits.shape))
for k, v in cap.items():
    assert v.shape == (4, 5, m.d)
    print(f"  {k}: {tuple(v.shape)}")
changed = ids.clone()
changed[:, 4] = (ans + 1) % P
with torch.no_grad():
    torch.testing.assert_close(m(changed)[:, 3], logits[:, 3])

scores = torch.zeros(2, 4, 2)
scores[:, 3] = torch.tensor([[10., 1.], [2., 20.]])
assert logit_diff(scores, [0, 1], [1, 0]) == 13.5

list_points(m)
train(m, train_pairs, test_pairs, steps=20, batch=64, log_every=10)
print("20-step train acc:", round(accuracy(m, train_pairs, n=512), 3))
print("smoke OK — model + hooks run; probes/patching/SAE/steering are TODOs")
