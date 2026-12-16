"""TODO 1 — linear probes: where is a+b computed?

Question: which layer's residual stream first carries the answer (a+b) % P,
and does it carry a and b separately first?
"""
import torch
import torch.optim as optim
import torch.nn as nn
from data import P, all_pairs, make_batch, split_pairs
from hooks import Capture
from model import TinyAdd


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
    # print(acts.shape, labels.shape)
    probe = nn.Linear(acts.shape[1], P)
    opt = optim.Adam(probe.parameters(), lr=0.005)
    ce = nn.CrossEntropyLoss()
    for i in range(50):
        opt.zero_grad()
        pred = probe(acts)
        loss = ce(pred,labels)
        loss.backward()
        opt.step()

    return probe



def main():
    model = TinyAdd(P=P, d=128)
    model.load_state_dict(torch.load("ckpt.pt")['state'])
    train_pairs, test_pairs = split_pairs(0.7, 0)
    acts, labels = collect(model, train_pairs)
    # collect stores a, b, and (a + b) % 113 as labels
    layer_probe = {}
    for label_col in range(labels.shape[1]):
        for layer_name, layer_act in acts.items():
            layer_probe[(label_col,layer_name)] = fit_probe(layer_act, labels[:,label_col])

    # eval
    
    pred_cols = ["a", "b",  "(a+b) % P"]
    print("training")
    for (label_col, layer_name), probe in layer_probe.items():
        # print(probe)
        probe_pred = torch.argmax(probe(acts[layer_name]), dim=-1)
        print(layer_name, pred_cols[label_col], "accuracy", torch.sum((probe_pred==labels[:,label_col]))/labels.shape[0])
        
    test_acts, test_labels = collect(model, test_pairs)
    print("test")
    for (label_col, layer_name), probe in layer_probe.items():
        # print(probe)
        probe_pred = torch.argmax(probe(test_acts[layer_name]), dim=-1)
        print(layer_name, pred_cols[label_col], "accuracy", torch.sum((probe_pred==test_labels[:,label_col]))/test_labels.shape[0])




if __name__ == "__main__":
    main()
