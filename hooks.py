"""Mini-Garcon: hook-based activation extraction.

Usage:
    with Capture(model) as cap:
        logits = model(ids)
    cap["blocks.1"]  # (B, T, d) residual stream after block 1
"""


class Capture:
    def __init__(self, model, names=None):
        self.model = model
        if names is None:
            n = len(model.blocks)
            names = (
                [f"blocks.{i}.attn" for i in range(n)]
                + [f"blocks.{i}.mlp" for i in range(n)]
                + [f"blocks.{i}" for i in range(n)]
            )
        self.names = names
        self.cache = {}
        self._handles = []

    def _hook(self, name):
        def fn(mod, inp, out):
            self.cache[name] = out.detach()

        return fn

    def __enter__(self):
        mods = dict(self.model.named_modules())
        modules = [(name, mods[name]) for name in self.names]
        for name, module in modules:
            self._handles.append(module.register_forward_hook(self._hook(name)))
        return self.cache

    def __exit__(self, *a):
        for h in self._handles:
            h.remove()
        self._handles.clear()


def list_points(model):
    for name, _ in model.named_modules():
        if name.startswith("blocks"):
            print(name)
