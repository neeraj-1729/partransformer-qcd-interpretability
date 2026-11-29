"""Load the public pretrained Particle Transformer and record its activations.

Requires weaver-core 0.4.x (tested: 0.4.17). The 2022 checkpoints also load
without error into weaver-core 0.5.x, whose rewritten attention gives
different outputs: accuracy falls from 0.79 to 0.27 on the same jets.
"""
from pathlib import Path

import torch

from .inputs import FEATURES

# Architecture of networks/example_ParticleTransformer.py in jet-universe/particle_transformer.
PART_CONFIG = dict(
    num_classes=10,
    pair_input_dim=4,
    use_pre_activation_pair=False,
    embed_dims=[128, 512, 128],
    pair_embed_dims=[64, 64, 64],
    num_heads=8,
    num_layers=8,
    num_cls_layers=2,
    block_params=None,
    cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
    fc_params=[],
    activation="gelu",
    trim=False,  # trimming only drops masked slots; keep shapes fixed for hooks
    for_inference=False,  # return logits, not softmax
)
WEIGHTS_URL = "https://raw.githubusercontent.com/jet-universe/particle_transformer/main/models/ParT_{}.pt"


def load_part(variant="kin", weights_dir="models", device="cpu", random_init_seed=None):
    """Pretrained ParT, or (random_init_seed set) an untrained one with the same
    architecture, the null control for SAE features."""
    from weaver.nn.model.ParticleTransformer import ParticleTransformer

    if random_init_seed is not None:
        torch.manual_seed(random_init_seed)
    model = ParticleTransformer(input_dim=len(FEATURES[variant]), **PART_CONFIG)
    if random_init_seed is None:
        sd = torch.load(Path(weights_dir) / f"ParT_{variant}.pt", map_location="cpu", weights_only=True)
        # The checkpoint wraps the network as `mod.` (ParticleTransformerWrapper).
        model.load_state_dict({k.removeprefix("mod."): v for k, v in sd.items()}, strict=True)
    return model.to(device).eval()


def live_norm_channels(variant="kin", weights_dir="models", min_gain=1e-2):
    """Indices of the final-LayerNorm channels whose |gain| exceeds `min_gain`.

    In the 2022 checkpoints only ~20 of the 128 channels of `norm` have a
    non-negligible gain (ParT_kin: 22 above 1e-2); the rest are constant up to
    ~1e-6, so `norm` is effectively low-dimensional.
    """
    import numpy as np

    sd = torch.load(Path(weights_dir) / f"ParT_{variant}.pt", map_location="cpu", weights_only=True)
    return np.flatnonzero(sd["mod.norm.weight"].abs().numpy() > min_gain)


def hook_points(model):
    """Named modules whose outputs form the residual stream.

    blocks.i: particle tokens after particle-attention block i.
    cls_blocks.j: class token after class-attention block j.
    norm: final jet embedding fed to the classifier head.
    weaver 0.4 is sequence-first: particle tokens are (P, N, 128) and the
    class token (1, N, 128); `run` returns everything batch-first.
    """
    points = {f"blocks.{i}": b for i, b in enumerate(model.blocks)}
    points.update({f"cls_blocks.{j}": b for j, b in enumerate(model.cls_blocks)})
    points["norm"] = model.norm
    return points


class ActivationRecorder:
    """Context manager capturing outputs of selected hook points on each forward."""

    def __init__(self, model, names):
        points = hook_points(model)
        self.acts = {}
        self._handles = [points[n].register_forward_hook(self._hook(n)) for n in names]

    def _hook(self, name):
        def fn(module, inputs, output):
            self.acts[name] = output.detach()
        return fn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()


@torch.no_grad()
def forward_from(model, hook, acts, padding_mask=None):
    """Logits from a stored activation onwards, as `run` returns it (batch-first).

    Supported hooks: the last particle block (acts (N, P, C), needs
    padding_mask (N, P), True on padded slots), the last class block and `norm`
    (acts (N, C)). Mirrors the end of weaver 0.4.17's ParticleTransformer.forward.
    """
    last_block = f"blocks.{len(model.blocks) - 1}"
    last_cls = f"cls_blocks.{len(model.cls_blocks) - 1}"
    acts = acts.float()
    if hook == last_block:
        x = acts.transpose(0, 1)  # (P, N, C)
        cls_tokens = model.cls_token.expand(1, x.size(1), -1)
        for block in model.cls_blocks:
            cls_tokens = block(x, x_cls=cls_tokens, padding_mask=padding_mask)
        return model.fc(model.norm(cls_tokens).squeeze(0))
    if hook == last_cls:
        return model.fc(model.norm(acts))
    if hook == "norm":
        return model.fc(acts)
    raise NotImplementedError(f"forward_from supports {last_block}, {last_cls} and norm, not {hook}")


@torch.no_grad()
def run(model, feats, vectors, mask, record=(), batch_size=512, device="cpu", pool_particles=True):
    """Return logits (N, 10) and recorded activations as numpy arrays.

    Particle-level hook points are mean-pooled over real particles when
    `pool_particles` is set, giving one (N, 128) vector per jet.
    """
    import numpy as np

    logits, acts = [], {n: [] for n in record}
    with ActivationRecorder(model, record) as rec:
        for s in range(0, len(feats), batch_size):
            x = torch.from_numpy(feats[s:s + batch_size]).to(device)
            v = torch.from_numpy(vectors[s:s + batch_size]).to(device)
            m = torch.from_numpy(mask[s:s + batch_size]).to(device)
            logits.append(model(x, v=v, mask=m).cpu().numpy())
            for n in record:
                a = rec.acts[n]
                if n.startswith("blocks."):
                    a = a.transpose(0, 1)  # (N, P, C)
                    if pool_particles:
                        w = m[:, 0, :, None]
                        a = (a * w).sum(1) / w.sum(1).clamp(min=1)
                else:
                    a = a[0]  # (N, C)
                acts[n].append(a.cpu().numpy())
    return np.concatenate(logits), {n: np.concatenate(a) for n, a in acts.items()}
