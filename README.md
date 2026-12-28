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
step     1  loss 4.8839  train acc: 0.012  test acc: 0.007
step  5000  loss 0.0019  train acc: 1.000  test acc: 1.000
```
![ckpt.accuracy.png](./ckpt.accuracy.png)
sort of grokking 

## parts

- `probe.py`: linear probes — which layer first carries (a+b) % P?

```
python probe.py

training
blocks.0 a accuracy tensor(0.4210)
blocks.1 a accuracy tensor(0.5565)
blocks.0 b accuracy tensor(0.4825)
blocks.1 b accuracy tensor(0.5900)
blocks.0 (a+b) % P accuracy tensor(0.7270)
blocks.1 (a+b) % P accuracy tensor(1.)
test
blocks.0 a accuracy tensor(0.2295)
blocks.1 a accuracy tensor(0.1320)
blocks.0 b accuracy tensor(0.2625)
blocks.1 b accuracy tensor(0.1555)
blocks.0 (a+b) % P accuracy tensor(0.4265)
blocks.1 (a+b) % P accuracy tensor(1.)
```
Information of mod sum can be recovered from the activation '=' of blocks.1 with linear probe trained to recover it -> this is trival because model own prediction head reads it. More interesting is how much we can recover before.

The closest is output of block0 (first layer) but predictability on train is much better than on test. Does it mean we can't solve this task with 1 layer transformer or I didn't train long enough?

A one layer transformer can sovle this task as being pointed out [here](https://arxiv.org/pdf/2301.05217#page=3) so it means because I'm using 2 layers model formed to produce an intermediate representation on layer 1 and doen't need to fully solve the problem. Next layer will do the rest of computation. 

Proof that this repo solves mod math with one layer:
```
python train.py --layers 1 --out ckpt1.pt
params: 228992
step     1  loss 4.9041  train acc: 0.011  test acc: 0.013
...
step  8000  loss 0.0017  train acc: 1.000  test acc: 1.000
```
![ckpt1.accuracy.png](./ckpt1.accuracy.png)

- `patch.py`: activation patching — which layer/position is causally necessary?
```
patching blocks.0 a 1.0
patching blocks.0 + 1.0
patching blocks.0 b 0.6759823687706299
patching blocks.0 = 0.4142229872812623
patching blocks.1 a 1.0
patching blocks.1 + 1.0
patching blocks.1 b 1.0
patching blocks.1 = 0.0
```
Patching last layer at position of equal sign before predicting the answer makes model predict the corrupted answer. 
Interestingly that if we patch first layer b or = then we are getting closer to corrupted answer as well -> first block state for b and = influences final prediction more.

- `sae.py`: sparse autoencoder on the residual stream — what features emerge?
- `steer.py`: steering vector — shift the output, before/after demo.

CPU-only. Runs on a MacBook Pro.
