"""Many small MLPs trained at once on one GPU (doc 16 section 7).

Every model has its own parameters, training rows, sample weights, validation rows, learning rate,
weight decay, dropout, loss and feature scaling. Parameters are stacked along a leading model axis and
the forward pass uses batched matrix products, so models never interact. Each model stops early on the
source averaged Brier score of its own unfiltered validation group.

Backbone. Five inputs, median imputed and standardised with that model's training rows, plus five
missingness indicators, then 128 and 64 units with GELU and dropout, then three logits.
Indicator weights start at zero (doc 16 A4).

mode "standard" covers A0, rules, C1, C2, B1, B2 (sample weights), W1 (generalized cross entropy) and
MT (an ordinal sensation head added to the preference head).
mode "mwnet" is W2, Meta-Weight-Net adapted. A small network maps each training vote's loss to a weight
in (0, 1), normalised to mean one in each mini batch, and is updated after a virtual SGD step so that the
classifier's log loss on the weighting group falls. Meta rows are drawn with probability proportional to
one over their source's size, so the meta objective weights weighting sources equally in expectation.
mode "mwnet_attn" is W2a (exploratory, doc 16 A11). The same meta step, but the weighting network is one
self attention layer over the mini batch. Each vote is a token carrying its loss, its preference class, its
standardised inputs and its missingness flags, so two votes with the same loss can get different weights.
Source identity is not a token feature.
mode "mwnet_feat" is W2f (doc 16 A12), the attention ablation of W2a. The same 14 token features, the same
projection to attn_dim units with a ReLU and the same sigmoid output, initialised from the same seed stream as
W2a so the shared parameters start equal, but with no attention layer. Each vote's weight then depends on that
vote alone. W2 against W2f asks what the extra vote features add. W2f against W2a asks what letting votes in a
mini batch see each other adds, together with the attention parameters that come with it.

Randomness. Initial parameters come from each model's own seed. Mini batches and dropout masks come from
one generator per batch of models, so a rerun of the same configuration reproduces exactly up to GPU
floating point nondeterminism."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

N_IN = 5
N_CLASSES = 3
N_SENS = 7


def device_report(device):
    info = {"device": str(device), "torch": torch.__version__}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info.update({"gpu": p.name, "capability": f"{p.major}.{p.minor}",
                     "memory_GB": round(p.total_memory / 1e9, 1), "cuda": torch.version.cuda})
    return info


def pick_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(name)
    if dev.type == "cuda":
        try:  # catches wheels built without kernels for this GPU (sm_120 needs CUDA 12.8 or newer builds)
            a = torch.randn(64, 64, device=dev)
            (a @ a).sum().item()
        except RuntimeError as e:
            raise RuntimeError("CUDA is visible but kernels do not run on this GPU. For an RTX 50 series card "
                               "install a PyTorch build for CUDA 12.8 or newer, see README.") from e
    return dev


class DataTensors:
    def __init__(self, df, device):
        x = df[["ta", "rh", "vel", "clo", "met"]].to_numpy(dtype=np.float32)
        miss = np.isnan(x)
        self.xraw = torch.tensor(np.where(miss, 0.0, x), dtype=torch.float32, device=device)
        self.miss = torch.tensor(miss.astype(np.float32), device=device)
        self.y = torch.tensor(df.y.to_numpy(), dtype=torch.long, device=device)
        self.cls = torch.tensor(df.cls.to_numpy() + 3, dtype=torch.long, device=device)  # 0..6
        self.src = torch.tensor(df.src.to_numpy(), dtype=torch.long, device=device)
        self.n_src = int(df.src.max()) + 1
        self.x_np = x
        self.device = device


def scaling_params(x_np, idx):
    """Median imputation and standardisation fitted on the rows a model trains on."""
    x = x_np[idx]
    med = np.nanmedian(np.where(np.isnan(x).all(axis=0), 0.0, x), axis=0) if len(x) else np.zeros(N_IN)
    med = np.where(np.isfinite(med), med, 0.0)
    xi = np.where(np.isnan(x), med, x)
    mu = xi.mean(axis=0)
    sd = xi.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return med.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def _pad(arrs, dtype, fill=0):
    L = max(len(a) for a in arrs)
    out = np.full((len(arrs), L), fill, dtype=dtype)
    for i, a in enumerate(arrs):
        out[i, :len(a)] = a
    return out


def _uniform(rng, shape, bound):
    return rng.uniform(-bound, bound, size=shape).astype(np.float32)


def init_params(seeds, hidden, aux, device):
    h1, h2 = hidden
    d_in = 2 * N_IN
    W1, b1, W2, b2, W3, b3, V, T0, TD = [], [], [], [], [], [], [], [], []
    for s in seeds:
        rng = np.random.default_rng(int(s))
        w1 = _uniform(rng, (d_in, h1), 1 / math.sqrt(d_in))
        w1[N_IN:, :] = 0.0  # indicator weights start at zero
        W1.append(w1); b1.append(_uniform(rng, (h1,), 1 / math.sqrt(d_in)))
        W2.append(_uniform(rng, (h1, h2), 1 / math.sqrt(h1))); b2.append(_uniform(rng, (h2,), 1 / math.sqrt(h1)))
        W3.append(_uniform(rng, (h2, N_CLASSES), 1 / math.sqrt(h2))); b3.append(_uniform(rng, (N_CLASSES,), 1 / math.sqrt(h2)))
        V.append(_uniform(rng, (h2, 1), 1 / math.sqrt(h2)))
        T0.append(np.array([-1.5], dtype=np.float32))
        TD.append(np.full((N_SENS - 2,), math.log(math.exp(0.6) - 1), dtype=np.float32))
    t = lambda a: torch.tensor(np.stack(a), device=device, requires_grad=True)
    p = {"W1": t(W1), "b1": t(b1), "W2": t(W2), "b2": t(b2), "W3": t(W3), "b3": t(b3)}
    if aux:
        p.update({"V": t(V), "T0": t(T0), "TD": t(TD)})
    return p


def init_meta(seeds, hidden, device):
    A1, c1, A2, c2 = [], [], [], []
    for s in seeds:
        rng = np.random.default_rng([int(s), 99])
        A1.append(_uniform(rng, (1, hidden), 1.0)); c1.append(_uniform(rng, (hidden,), 1.0))
        A2.append(_uniform(rng, (hidden, 1), 1 / math.sqrt(hidden))); c2.append(_uniform(rng, (1,), 1 / math.sqrt(hidden)))
    t = lambda a: torch.tensor(np.stack(a), device=device, requires_grad=True)
    return {"A1": t(A1), "c1": t(c1), "A2": t(A2), "c2": t(c2)}


def forward(p, xr, ms, med, mu, sd, drop, train, gen=None):
    x = torch.where(ms > 0, med[:, None, :], xr)
    x = (x - mu[:, None, :]) / sd[:, None, :]
    x = torch.cat([x, ms], dim=-1)
    h = F.gelu(torch.baddbmm(p["b1"].unsqueeze(1), x, p["W1"]))
    if train:
        h = _dropout(h, drop, gen)
    h = F.gelu(torch.baddbmm(p["b2"].unsqueeze(1), h, p["W2"]))
    if train:
        h = _dropout(h, drop, gen)
    logits = torch.baddbmm(p["b3"].unsqueeze(1), h, p["W3"])
    aux = torch.bmm(h, p["V"]).squeeze(-1) if "V" in p else None
    return logits, aux


def _dropout(h, drop, gen):
    keep_p = (1.0 - drop)[:, None, None]
    u = torch.rand(h.shape, device=h.device, generator=gen)
    return h * (u < keep_p).to(h.dtype) / keep_p


def weight_net(m, loss):
    z = loss.unsqueeze(-1)
    h = torch.relu(torch.baddbmm(m["c1"].unsqueeze(1), z, m["A1"]))
    return torch.sigmoid(torch.baddbmm(m["c2"].unsqueeze(1), h, m["A2"])).squeeze(-1)


N_TOKEN = 1 + N_CLASSES + 2 * N_IN  # loss, class one hot, standardised inputs, missingness flags


def init_meta_attn(seeds, dim, device):
    Wf, bf, Wq, Wk, Wv, Wo, bo = [], [], [], [], [], [], []
    for s in seeds:
        rng = np.random.default_rng([int(s), 98])
        Wf.append(_uniform(rng, (N_TOKEN, dim), 1 / math.sqrt(N_TOKEN))); bf.append(_uniform(rng, (dim,), 1 / math.sqrt(N_TOKEN)))
        Wq.append(_uniform(rng, (dim, dim), 1 / math.sqrt(dim)))
        Wk.append(_uniform(rng, (dim, dim), 1 / math.sqrt(dim)))
        Wv.append(_uniform(rng, (dim, dim), 1 / math.sqrt(dim)))
        Wo.append(_uniform(rng, (dim, 1), 0.1 / math.sqrt(dim))); bo.append(np.zeros((1,), np.float32))
    t = lambda a: torch.tensor(np.stack(a), device=device, requires_grad=True)
    return {"Wf": t(Wf), "bf": t(bf), "Wq": t(Wq), "Wk": t(Wk), "Wv": t(Wv), "Wo": t(Wo), "bo": t(bo)}


def token_features(ce, yb, xr, ms, med, mu, sd):
    """(M, B, N_TOKEN) features for the attention weighter. Nothing here carries a gradient to the classifier."""
    xs = (torch.where(ms > 0, med[:, None, :], xr) - mu[:, None, :]) / sd[:, None, :]
    oh = F.one_hot(yb, N_CLASSES).to(xs.dtype)
    return torch.cat([ce.detach().unsqueeze(-1), oh, xs, ms], dim=-1)


def init_meta_feat(seeds, dim, device):
    """W2f. W2a's parameters for the same seeds, keeping the projection and the output only."""
    m = init_meta_attn(seeds, dim, device)
    return {k: m[k] for k in ("Wf", "bf", "Wo", "bo")}


def feat_weight_net(m, feats):
    h = F.relu(torch.baddbmm(m["bf"].unsqueeze(1), feats, m["Wf"]))
    return torch.sigmoid(torch.baddbmm(m["bo"].unsqueeze(1), h, m["Wo"])).squeeze(-1)


def meta_param_count(mode, mcfg):
    """Parameters of one weighting network, for the logs (A12)."""
    if mode == "mwnet":
        h = mcfg["meta_hidden"]
        return 1 * h + h + h + 1
    d = mcfg["attn_dim"]
    base = N_TOKEN * d + d + d + 1
    return base + (3 * d * d if mode == "mwnet_attn" else 0)


def weigh_votes(meta, mode, ce, yb, xr, ms, med, mu, sd, mcfg):
    """Raw weights in (0, 1) for one mini batch of every model, before normalising to mean one."""
    if mode == "mwnet":
        return weight_net(meta, ce.detach())
    feats = token_features(ce, yb, xr, ms, med, mu, sd)
    if mode == "mwnet_attn":
        return attn_weight_net(meta, feats, mcfg["attn_heads"])
    return feat_weight_net(meta, feats)


def attn_weight_net(m, feats, heads):
    h = F.relu(torch.baddbmm(m["bf"].unsqueeze(1), feats, m["Wf"]))
    M, B, d = h.shape
    dh = d // heads
    split = lambda z: z.view(M, B, heads, dh).transpose(1, 2).reshape(M * heads, B, dh)
    q, k, v = split(torch.bmm(h, m["Wq"])), split(torch.bmm(h, m["Wk"])), split(torch.bmm(h, m["Wv"]))
    a = torch.softmax(torch.bmm(q, k.transpose(1, 2)) / math.sqrt(dh), dim=-1)
    z = torch.bmm(a, v).view(M, heads, B, dh).transpose(1, 2).reshape(M, B, d)
    h = h + z
    return torch.sigmoid(torch.baddbmm(m["bo"].unsqueeze(1), h, m["Wo"])).squeeze(-1)


LOSS_BINS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, float("inf")]


@torch.no_grad()
def weight_diagnostics(state, data, specs, mcfg, max_rows=4096, seed=0):
    """What the trained weighting network does to training votes, for the learned weight figure.
    The classifier is taken at its best epoch and the weighting network at the end of training. Votes are
    drawn from each model's training rows and fed in mini batches of the training size, normalised to mean one
    as in training. Returns two lists of rows. Group rows give the mean weight by preference class and strong
    sensation. Curve rows give the mean weight by loss bin and, for W2, the raw weight function on a loss grid."""
    p, meta, mode = state["params"], state["meta"], state["mode"]
    B = mcfg["batch_size"]
    rng = np.random.default_rng(seed)
    n = min(max_rows, min(len(s["train_idx"]) for s in specs))
    idx = torch.tensor(np.stack([rng.choice(s["train_idx"], size=n, replace=False) for s in specs]), device=data.device)
    W, Lo = [], []
    for a in range(0, n - 1, B):
        ib = idx[:, a:a + B]
        xr, ms, yb = data.xraw[ib], data.miss[ib], data.y[ib]
        logits, _ = forward(p, xr, ms, state["med"], state["mu"], state["sd"], None, False)
        ce = -torch.log_softmax(logits, -1).gather(-1, yb.unsqueeze(-1)).squeeze(-1)
        wv = weigh_votes(meta, mode, ce, yb, xr, ms, state["med"], state["mu"], state["sd"], mcfg)
        W.append(wv / (wv.mean(1, keepdim=True) + 1e-8))
        Lo.append(ce)
    W, Lo = torch.cat(W, 1).cpu().numpy(), torch.cat(Lo, 1).cpu().numpy()
    used = idx[:, :W.shape[1]]
    y = data.y[used].cpu().numpy()
    cls = data.cls[used].cpu().numpy()
    strong = (cls <= 1) | (cls >= 5)
    groups, curve = [], []
    for i, s in enumerate(specs):
        for c in range(N_CLASSES):
            for st_flag in (False, True):
                m = (y[i] == c) & (strong[i] == st_flag)
                if m.any():
                    groups.append({"tag": s["tag"], "class": c, "strong_sensation": bool(st_flag), "n": int(m.sum()),
                                   "mean_weight": float(W[i][m].mean()), "mean_loss": float(Lo[i][m].mean())})
        b = np.digitize(Lo[i], LOSS_BINS[1:-1])
        for j in range(len(LOSS_BINS) - 1):
            m = b == j
            if m.any():
                curve.append({"tag": s["tag"], "kind": "training_rows", "loss_lo": LOSS_BINS[j], "loss_hi": LOSS_BINS[j + 1],
                              "n": int(m.sum()), "mean_weight": float(W[i][m].mean())})
    if mode == "mwnet":
        grid = torch.linspace(0.0, 6.0, 61, device=data.device)
        raw = weight_net(meta, grid.unsqueeze(0).expand(len(specs), -1)).cpu().numpy()
        for i, s in enumerate(specs):
            for g, w in zip(grid.cpu().numpy(), raw[i]):
                curve.append({"tag": s["tag"], "kind": "raw_function", "loss_lo": float(g), "loss_hi": float(g),
                              "n": 0, "mean_weight": float(w)})
    return groups, curve


def ordinal_loss(p, aux_s, cls):
    thr = torch.cat([p["T0"], p["T0"] + torch.cumsum(F.softplus(p["TD"]), dim=1)], dim=1)  # (M, 6) ordered
    logits = aux_s.unsqueeze(-1) - thr[:, None, :]
    target = (cls.unsqueeze(-1) > torch.arange(N_SENS - 1, device=cls.device)).to(logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(-1)


class StackedAdamW:
    """AdamW with a learning rate and weight decay per model (leading axis)."""

    def __init__(self, params, lr, wd, decay_keys, betas=(0.9, 0.999), eps=1e-8):
        self.p = params
        self.lr, self.wd = lr, wd
        self.decay = decay_keys
        self.b1, self.b2, self.eps = betas[0], betas[1], eps
        self.m = {k: torch.zeros_like(v) for k, v in params.items()}
        self.v = {k: torch.zeros_like(v) for k, v in params.items()}
        self.t = 0

    @torch.no_grad()
    def step(self, grads, active):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for (k, p), g in zip(self.p.items(), grads):
            if g is None:
                continue
            m, v = self.m[k], self.v[k]
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            shape = (-1,) + (1,) * (p.dim() - 1)
            lr = (self.lr * active).view(shape)
            if k in self.decay:
                p.mul_(1 - lr * self.wd.view(shape))
            p.sub_(lr * (m / c1) / ((v / c2).sqrt() + self.eps))


@torch.no_grad()
def _val_brier(p, data, vidx, vlen, med, mu, sd, chunk_rows, lscale):
    """Source averaged Brier score of every model on its own validation rows."""
    M, Vmax = vidx.shape
    S = data.n_src
    sums = torch.zeros(M * S, device=vidx.device, dtype=torch.float64)
    cnts = torch.zeros(M * S, device=vidx.device, dtype=torch.float64)
    ar = torch.arange(M, device=vidx.device)[:, None]
    for a in range(0, Vmax, chunk_rows):
        idx = vidx[:, a:a + chunk_rows]
        valid = (torch.arange(a, a + idx.shape[1], device=idx.device)[None, :] < vlen[:, None])
        logits, _ = forward(p, data.xraw[idx], data.miss[idx], med, mu, sd, None, False)
        pr = torch.softmax(logits * lscale[:, None, None], -1)
        oh = F.one_hot(data.y[idx], N_CLASSES).to(pr.dtype)
        b = ((pr - oh) ** 2).sum(-1)
        flat = (ar * S + data.src[idx])[valid]
        sums.index_add_(0, flat, b[valid].double())
        cnts.index_add_(0, flat, torch.ones_like(flat, dtype=torch.float64))
    sums, cnts = sums.view(M, S), cnts.view(M, S)
    per = torch.where(cnts > 0, sums / cnts.clamp(min=1), torch.zeros_like(sums))
    return (per.sum(1) / (cnts > 0).sum(1).clamp(min=1)).float()


def train_batch(specs, data, mcfg, mode="standard", seed=0, log=None):
    """Train a list of model specs together. Each spec is a dict with
    train_idx, val_idx, weights (or None), lr, weight_decay, dropout, loss ('ce' or 'gce'), aux (lambda, 0 for none),
    seed, tag, and for mode 'mwnet' also meta_idx and meta_prob.
    Returns per model results and the best parameters (for predict)."""
    dev = data.device
    M = len(specs)
    B = mcfg["batch_size"]
    t0 = time.time()
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))

    tidx = torch.tensor(_pad([s["train_idx"] for s in specs], np.int64), device=dev)
    tlen = torch.tensor([len(s["train_idx"]) for s in specs], device=dev, dtype=torch.float32)
    w_list = []
    for s in specs:
        w = np.ones(len(s["train_idx"]), np.float32) if s.get("weights") is None else np.asarray(s["weights"], np.float32)
        w_list.append(w / w.mean())
    tw = torch.tensor(_pad(w_list, np.float32), device=dev)
    vidx = torch.tensor(_pad([s["val_idx"] for s in specs], np.int64), device=dev)
    vlen = torch.tensor([len(s["val_idx"]) for s in specs], device=dev)
    sc = [scaling_params(data.x_np, s["train_idx"]) for s in specs]
    med = torch.tensor(np.stack([a for a, _, _ in sc]), device=dev)
    mu = torch.tensor(np.stack([b for _, b, _ in sc]), device=dev)
    sd = torch.tensor(np.stack([c for _, _, c in sc]), device=dev)
    lr = torch.tensor([s["lr"] for s in specs], device=dev)
    wd = torch.tensor([s["weight_decay"] for s in specs], device=dev)
    drop = torch.tensor([s["dropout"] for s in specs], device=dev)
    is_gce = torch.tensor([s.get("loss", "ce") == "gce" for s in specs], device=dev)
    lam = torch.tensor([float(s.get("aux", 0.0)) for s in specs], device=dev)
    use_aux = bool((lam > 0).any())
    q = mcfg["gce_q"]
    # The generalized cross entropy minimiser is p proportional to pi^(1/(1-q)), so a GCE model's
    # probability estimate is softmax((1-q) * logits). Used for stopping, selection and prediction.
    lscale = torch.where(is_gce, torch.tensor(1.0 - q, device=dev), torch.tensor(1.0, device=dev))

    p = init_params([s["seed"] for s in specs], mcfg["hidden"], use_aux, dev)
    opt = StackedAdamW(p, lr, wd, decay_keys={"W1", "W2", "W3", "V"})
    meta = None
    if mode in ("mwnet", "mwnet_attn", "mwnet_feat"):
        if mode == "mwnet":
            meta = init_meta([s["seed"] for s in specs], mcfg["meta_hidden"], dev)
            mdecay = {"A1", "A2"}
        elif mode == "mwnet_attn":
            meta = init_meta_attn([s["seed"] for s in specs], mcfg["attn_dim"], dev)
            mdecay = {"Wf", "Wq", "Wk", "Wv", "Wo"}
        else:
            meta = init_meta_feat([s["seed"] for s in specs], mcfg["attn_dim"], dev)
            mdecay = {"Wf", "Wo"}
        mopt = StackedAdamW(meta, torch.full((M,), mcfg["meta_lr"], device=dev),
                            torch.full((M,), mcfg["meta_weight_decay"], device=dev), decay_keys=mdecay)
        midx = torch.tensor(_pad([s["meta_idx"] for s in specs], np.int64), device=dev)
        mprob = torch.tensor(_pad([s["meta_prob"] for s in specs], np.float64, 0.0), device=dev).float()
        Bm = mcfg["meta_batch_size"]
        vlr = mcfg["virtual_lr"]

    best = {k: v.detach().clone() for k, v in p.items()}
    best_score = torch.full((M,), float("inf"), device=dev)
    best_epoch = torch.zeros(M, dtype=torch.long, device=dev)
    bad = torch.zeros(M, dtype=torch.long, device=dev)
    active = torch.ones(M, device=dev)
    steps = int(math.ceil(float(tlen.max().item()) / B))
    chunk_rows = max(256, int(2 ** 27 // (M * mcfg["hidden"][0])))
    keys = list(p.keys())
    epochs_run = 0
    for epoch in range(mcfg["max_epochs"]):
        for _ in range(steps):
            pos = (torch.rand((M, B), device=dev, generator=gen) * tlen[:, None]).long()
            idx = tidx.gather(1, pos)
            w = tw.gather(1, pos)
            xr, ms, yb = data.xraw[idx], data.miss[idx], data.y[idx]
            logits, aux_s = forward(p, xr, ms, med, mu, sd, drop, True, gen)
            logp = torch.log_softmax(logits, -1)
            ce = -logp.gather(-1, yb.unsqueeze(-1)).squeeze(-1)
            if mode == "standard":
                loss_i = torch.where(is_gce[:, None], (1 - torch.exp(-ce * q)) / q, ce)
                if use_aux:
                    loss_i = loss_i + lam[:, None] * ordinal_loss(p, aux_s, data.cls[idx])
                L = (w * loss_i).mean(1).sum()
                grads = torch.autograd.grad(L, [p[k] for k in keys])
            else:
                mpos = torch.multinomial(mprob, Bm, replacement=True, generator=gen)
                mi = midx.gather(1, mpos)
                weigh = lambda: weigh_votes(meta, mode, ce, yb, xr, ms, med, mu, sd, mcfg)
                wv = weigh()
                wn = wv / (wv.mean(1, keepdim=True) + 1e-8)
                Lv = (wn * ce).mean(1).sum()
                g = torch.autograd.grad(Lv, [p[k] for k in keys], create_graph=True)
                p_virtual = {k: p[k] - vlr * gk for k, gk in zip(keys, g)}
                ml, _ = forward(p_virtual, data.xraw[mi], data.miss[mi], med, mu, sd, None, False)
                mloss = F.cross_entropy(ml.reshape(-1, N_CLASSES), data.y[mi].reshape(-1), reduction="none")
                mloss = mloss.view(M, Bm).mean(1).sum()
                gm = torch.autograd.grad(mloss, [meta[k] for k in meta])
                mopt.step(gm, active)
                with torch.no_grad():
                    wv = weigh()
                    wn = wv / (wv.mean(1, keepdim=True) + 1e-8)
                L = (wn * ce).mean(1).sum()
                grads = torch.autograd.grad(L, [p[k] for k in keys])
            opt.step(grads, active)
        epochs_run = epoch + 1
        score = _val_brier(p, data, vidx, vlen, med, mu, sd, chunk_rows, lscale)
        improved = (score < best_score - mcfg["min_delta"]) & (active > 0)
        with torch.no_grad():
            for k in keys:
                best[k][improved] = p[k][improved].detach()
        best_score = torch.where(improved, score, best_score)
        best_epoch = torch.where(improved, torch.full_like(best_epoch, epoch + 1), best_epoch)
        bad = torch.where(improved, torch.zeros_like(bad), bad + 1)
        active = active * (bad < mcfg["patience"]).float()
        if log is not None and (epoch % 10 == 0 or active.sum() == 0):
            log(f"    epoch {epoch + 1}: {int(active.sum().item())}/{M} models still improving, "
                f"median best val Brier {best_score.median().item():.4f}")
        if active.sum() == 0:
            break
    if dev.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.time() - t0
    out = []
    bs = best_score.cpu().numpy()
    be = best_epoch.cpu().numpy()
    for i, s in enumerate(specs):
        out.append({"tag": s["tag"], "best_val_brier": float(bs[i]), "best_epoch": int(be[i]),
                    "n_train": int(len(s["train_idx"])), "n_val": int(len(s["val_idx"]))})
    state = {"params": best, "med": med, "mu": mu, "sd": sd, "lscale": lscale, "mode": mode,
             "meta": {k: v.detach() for k, v in meta.items()} if meta is not None else None}
    timing = {"mode": mode, "n_models": M, "epochs_run": epochs_run, "steps_per_epoch": steps,
              "seconds": seconds, "model_epochs": M * epochs_run,
              "meta_params_per_model": meta_param_count(mode, mcfg) if meta is not None else 0}
    return out, state, timing


@torch.no_grad()
def predict(state, data, rows, chunk=4096):
    """Probabilities of every model in the batch on the same rows. Returns array (M, n, 3)."""
    p = state["params"]
    M = p["W1"].shape[0]
    rows_t = torch.tensor(np.asarray(rows, dtype=np.int64), device=data.device)
    outs = []
    for a in range(0, len(rows_t), chunk):
        r = rows_t[a:a + chunk]
        xr = data.xraw[r].unsqueeze(0).expand(M, -1, -1)
        ms = data.miss[r].unsqueeze(0).expand(M, -1, -1)
        logits, _ = forward(p, xr, ms, state["med"], state["mu"], state["sd"], None, False)
        outs.append(torch.softmax(logits * state["lscale"][:, None, None], -1).cpu())
    return torch.cat(outs, dim=1).numpy() if outs else np.zeros((M, 0, N_CLASSES), np.float32)
