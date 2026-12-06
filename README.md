# tiny-interp (study base)

Toy-scale scaffold for Anthropic's Interpretability research-engineer
example projects: "Garcon" (instrument an LLM, extract internal
activations) + steered inference — at toy scale, on a 2-layer transformer
trained on modular addition (the grokking task).

Task: [a, +, b, =] -> (a+b) % 113. The sum is never written out, so it
must be computed in hidden state.

## Run

    pip install -r requirements.txt
    python smoke.py        # shapes + hooks, no full training
    python train.py        # ~10 min on this VM; converged by ~600 steps,
                           # so --steps 800 is a quick run (train acc ~1.0)

## TODO (yours)

- `probe.py`: linear probes — which layer first carries (a+b) % P?
- `patch.py`: activation patching — which layer/position is causally necessary?
- `sae.py`: sparse autoencoder on the residual stream — what features emerge?
- `steer.py`: steering vector — shift the output, before/after demo.

CPU-only. Runs on a MacBook Pro.
