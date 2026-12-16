# tiny-interp

Example for mechanistic interpretability: instrument a small
transformer, extract its internal activations, probe and patch them, and
steer its output — on a 2-layer transformer trained on modular addition
(the grokking task).

Task: [a, +, b, =] -> (a+b) % 113. The sum is never written out, so it
must be computed in hidden state.

## Run

    pip install -r requirements.txt
    python smoke.py        # shapes + hooks, no full training
    python train.py         

## TODO (yours)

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
