"""Top-k sparse autoencoder for model activations.

z = TopK(ReLU(W_enc (x - b_dec) + b_enc)),  x_hat = W_dec z + b_dec,
with unit-norm decoder columns and a plain reconstruction loss; sparsity is
fixed by k instead of an L1 penalty (Gao et al., "Scaling and evaluating
sparse autoencoders", arXiv:2406.04093). Optionally, their auxiliary-k loss
keeps latents from dying (see `train_sae`).
"""
import numpy as np
import torch
from torch import nn


class TopKSAE(nn.Module):
    def __init__(self, d_in, n_latents, k):
        super().__init__()
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.enc = nn.Linear(d_in, n_latents)
        self.dec = nn.Linear(n_latents, d_in, bias=False)
        nn.init.kaiming_uniform_(self.dec.weight)
        self.normalise_decoder()
        # Encoder starts as the decoder transpose, a common stable choice.
        self.enc.weight.data = self.dec.weight.data.T.clone()
        nn.init.zeros_(self.enc.bias)

    @torch.no_grad()
    def normalise_decoder(self):
        self.dec.weight.data /= self.dec.weight.data.norm(dim=0, keepdim=True).clamp(min=1e-8)

    def encode(self, x):
        pre = torch.relu(self.enc(x - self.b_dec))
        top = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, top.indices, top.values)

    def forward(self, x):
        z = self.encode(x)
        return self.dec(z) + self.b_dec, z


@torch.no_grad()
def _resample_dead(model, opt, x_all, dead, rng, device, n_probe=65536):
    """Re-point dead latents at the residuals of poorly reconstructed inputs.

    Inputs are drawn with probability proportional to their squared loss
    (Bricken et al., "Towards Monosemanticity", 2023). Each dead latent gets the
    unit residual of one such input as its decoder column and the same
    direction, at the mean norm of the live encoder rows, as its encoder row;
    its encoder bias and Adam state are reset.
    """
    idx = torch.from_numpy(rng.choice(len(x_all), min(n_probe, len(x_all)), replace=False)).to(x_all.device)
    x = x_all[idx].to(device)
    err = x - model(x)[0]
    w = (err ** 2).sum(-1) ** 2
    d = dead.nonzero().squeeze(1)
    pick = torch.multinomial(w / w.sum(), len(d), replacement=len(d) > len(w))
    dirs = err[pick] / err[pick].norm(dim=1, keepdim=True).clamp(min=1e-8)
    enc_norm = model.enc.weight[~dead].norm(dim=1).mean() if (~dead).any() else 1.0
    model.dec.weight[:, d] = dirs.T
    model.enc.weight[d] = dirs * enc_norm
    model.enc.bias[d] = 0
    for param, sel in ((model.dec.weight, (slice(None), d)), (model.enc.weight, (d,)), (model.enc.bias, (d,))):
        for buf in ("exp_avg", "exp_avg_sq"):
            if buf in opt.state.get(param, {}):
                opt.state[param][buf][sel] = 0
    return len(d)


@torch.no_grad()
def geometric_median(x, iters=100, tol=1e-6):
    """Weiszfeld iteration on the rows of x."""
    m = x.mean(0)
    for _ in range(iters):
        w = 1 / (x - m).norm(dim=1).clamp(min=1e-8)
        new = (w[:, None] * x).sum(0) / w.sum()
        if (new - m).norm() < tol * m.norm().clamp(min=1):
            return new
        m = new
    return m


def train_sae(acts, n_latents=1024, k=16, epochs=20, batch_size=4096, lr=1e-3, device="cpu", seed=0, log=print,
              aux_k=0, aux_alpha=1 / 32, dead_after=None, resample_every=0, resample_until=0,
              aux_relu=False, grad_project=False, adam_eps=1e-8, init_from_data=False):
    """Train on (N, d) activations; returns the model and the per-feature scaling used.

    Activations are centred and scaled to unit mean squared norm before
    training; `encode_numpy` applies the same transform.

    With aux_k > 0, a latent is dead once it has not fired on the last
    `dead_after` training samples (default: one epoch). The top aux_k dead
    latents then reconstruct the main reconstruction error, and their
    normalised MSE is added with weight aux_alpha (Gao et al., section A.2).
    The auxiliary path uses the raw pre-activations, without the ReLU: dead
    latents usually have negative pre-activations on every input, and through
    a ReLU they would get no gradient at all.

    With resample_every > 0, latents dead at the end of every
    resample_every-th epoch (up to epoch resample_until) are resampled
    (`_resample_dead`); training then continues without resampling.

    Options of Gao et al.'s recipe (all off by default): aux_relu applies
    the ReLU to the auxiliary top-k as their code does; grad_project removes
    the component of each decoder column's gradient along the column before
    the Adam step; init_from_data sets b_dec to the geometric median of 32768
    training samples and rescales the encoder so that reconstructions at
    initialisation match the input norm; adam_eps is Adam's epsilon.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if acts.dtype == np.float16:  # large inputs: normalise in chunks of float32 on the device
        chunks = range(0, len(acts), 1 << 20)
        mean = (sum(acts[s:s + (1 << 20)].astype(np.float64).sum(0) for s in chunks) / len(acts)).astype(np.float32)
        scale = np.float32(np.sqrt(sum(((acts[s:s + (1 << 20)].astype(np.float32) - mean) ** 2).sum(1).astype(np.float64).sum()
                                       for s in chunks) / len(acts)))
        x_all = torch.empty(acts.shape, dtype=torch.float32, device=device)
        for s in chunks:
            x_all[s:s + (1 << 20)] = torch.from_numpy((acts[s:s + (1 << 20)].astype(np.float32) - mean) / scale).to(device)
    else:
        mean = acts.mean(0)
        scale = np.sqrt(((acts - mean) ** 2).sum(1).mean())
        x_all = torch.from_numpy(((acts - mean) / scale).astype(np.float32)).to(device)
    model = TopKSAE(acts.shape[1], n_latents, k).to(device)
    if init_from_data:
        with torch.no_grad():
            probe = x_all[torch.from_numpy(rng.choice(len(x_all), min(32768, len(x_all)), replace=False)).to(device)]
            model.b_dec.copy_(geometric_median(probe))
            x_hat = model(probe)[0] - model.b_dec
            model.enc.weight /= (x_hat.norm(dim=1).mean() / (probe - model.b_dec).norm(dim=1).mean()).clamp(min=1e-8)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=adam_eps)
    dead_after = dead_after or len(x_all)
    since_fired = torch.zeros(n_latents, dtype=torch.long, device=device)
    for ep in range(epochs):
        perm = rng.permutation(len(x_all))
        fired = torch.zeros(n_latents, dtype=torch.bool, device=device)
        tot = tot_aux = 0.0
        for s in range(0, len(perm), batch_size):
            x = x_all[torch.from_numpy(perm[s:s + batch_size]).to(device)]
            x_hat, z = model(x)
            loss = ((x_hat - x) ** 2).sum(-1).mean()
            aux = torch.zeros((), device=device)
            dead = since_fired >= dead_after
            if aux_k and dead.any():
                pre = model.enc(x - model.b_dec).masked_fill(~dead, float("-inf"))
                top = pre.topk(min(aux_k, int(dead.sum())), dim=-1)
                vals = torch.relu(top.values) if aux_relu else top.values
                e_hat = model.dec(torch.zeros_like(pre).scatter_(-1, top.indices, vals))
                e = (x - x_hat).detach()
                aux = ((e_hat - e) ** 2).sum(-1).mean() / (e ** 2).sum(-1).mean().clamp(min=1e-12)
            opt.zero_grad()
            (loss + aux_alpha * aux).backward()
            if grad_project:
                with torch.no_grad():  # with autograd on, each step kept a decoder-sized graph alive (2 MiB at L4096)
                    w, g = model.dec.weight, model.dec.weight.grad
                    g -= (w * g).sum(0, keepdim=True) * w
            opt.step()
            model.normalise_decoder()
            active = (z > 0).any(0)
            fired |= active
            since_fired += len(x)
            since_fired[active] = 0
            tot += loss.item() * len(x)
            tot_aux += aux.item() * len(x)
        msg = f"epoch {ep + 1}: mse {tot / len(perm):.4f}, dead latents {(~fired).float().mean().item():.1%}"
        if aux_k:
            msg += f", aux nmse {tot_aux / len(perm):.4f}"
        if resample_every and (ep + 1) % resample_every == 0 and ep + 1 <= resample_until:
            dead = since_fired >= dead_after
            if dead.any():
                msg += f", resampled {_resample_dead(model, opt, x_all, dead, rng, device)}"
                since_fired[dead] = 0
        log(msg)
    model.norm_mean, model.norm_scale = mean, scale
    return model


@torch.no_grad()
def encode_numpy(model, acts, batch_size=8192, device="cpu"):
    x = torch.from_numpy(((acts - model.norm_mean) / model.norm_scale).astype(np.float32))
    return np.concatenate([model.encode(x[s:s + batch_size].to(device)).cpu().numpy()
                           for s in range(0, len(x), batch_size)])


@torch.no_grad()
def fraction_variance_unexplained(model, acts, device="cpu"):
    x = torch.from_numpy(((acts - model.norm_mean) / model.norm_scale).astype(np.float32)).to(device)
    x_hat, _ = model(x)
    return (((x_hat - x) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()).item()


@torch.no_grad()
def heldout_stats(model, acts, batch_size=65536, device="cpu"):
    """FVU and per-latent activation frequency on (N, d) activations, in batches."""
    err = tot = 0.0
    fired = torch.zeros(model.enc.out_features, dtype=torch.float64, device=device)
    x_mean = torch.from_numpy(((acts.mean(0) - model.norm_mean) / model.norm_scale).astype(np.float32)).to(device)
    for s in range(0, len(acts), batch_size):
        x = torch.from_numpy(((acts[s:s + batch_size] - model.norm_mean) / model.norm_scale).astype(np.float32)).to(device)
        x_hat, z = model(x)
        err += ((x_hat - x) ** 2).sum().item()
        tot += ((x - x_mean) ** 2).sum().item()
        fired += (z > 0).sum(0)
    return err / tot, (fired / len(acts)).cpu().numpy()
