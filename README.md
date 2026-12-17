# tiny-interp

Example for mechanistic interpretability: instrument a small
transformer, extract its internal activations, probe and patch them, and
steer its output. On a 2-layer transformer trained on modular addition.

Task: [a, +, b, =] -> (a+b) % 113. The sum is never written out, so it
must be computed in hidden state.

This repo is based on [Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/pdf/2301.05217)

## Run

    pip install -r requirements.txt
    python smoke.py        # shapes + hooks, no full training
    python train.py         

```
python train.py
params: 427264
step     1  loss 4.8839 train acc: 0.012 test acc: 0.007
step   200  loss 2.6103 train acc: 0.445 test acc: 0.001
step   400  loss 0.0095 train acc: 1.000 test acc: 0.011
step   600  loss 0.0053 train acc: 1.000 test acc: 0.011
step   800  loss 0.0044 train acc: 1.000 test acc: 0.024
step  1000  loss 0.0034 train acc: 1.000 test acc: 0.013
step  1200  loss 0.0029 train acc: 1.000 test acc: 0.025
step  1400  loss 0.0025 train acc: 1.000 test acc: 0.021
step  1600  loss 0.0021 train acc: 1.000 test acc: 0.032
step  1800  loss 0.0018 train acc: 1.000 test acc: 0.030
step  2000  loss 0.0015 train acc: 1.000 test acc: 0.032
step  2200  loss 1.0509 train acc: 0.639 test acc: 0.237
step  2400  loss 0.0087 train acc: 1.000 test acc: 0.945
step  2600  loss 0.0035 train acc: 1.000 test acc: 0.988
step  2800  loss 0.0030 train acc: 1.000 test acc: 0.992
step  3000  loss 0.0026 train acc: 1.000 test acc: 0.993
step  3200  loss 0.0023 train acc: 1.000 test acc: 0.995
step  3400  loss 0.0020 train acc: 1.000 test acc: 0.999
step  3600  loss 0.0015 train acc: 1.000 test acc: 1.000
```
sort of grokking 

## parts

- `probe.py`: linear probes — which layer first carries (a+b) % P?

```
python probe.py

blocks.0 a accuracy tensor(0.6130)
blocks.1 a accuracy tensor(0.8840)
blocks.0 b accuracy tensor(0.6215)
blocks.1 b accuracy tensor(0.8885)
blocks.0 (a+b) % P accuracy tensor(0.2380)
blocks.1 (a+b) % P accuracy tensor(1.)
```
This means that information of mod sum is carried in ouput embedding of blocks.1. The linear probe can be trained to recover it


- `patch.py`: activation patching — which layer/position is causally necessary?
- `sae.py`: sparse autoencoder on the residual stream — what features emerge?
- `steer.py`: steering vector — shift the output, before/after demo.

CPU-only. Runs on a MacBook Pro.
