"""Shared code for Proposal C (Is attention low-rank?): model loading, matrix extraction,
spectral measures, and a hook that lets us edit GPT-2's attention matrices inside the forward pass."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from transformers.models.gpt2 import modeling_gpt2

# ---------------------------------------------------------------- attention hook
# GPT-2's eager attention looks up `eager_attention_forward` in its module at call time,
# so replacing it lets us edit each head's attention matrix A before it multiplies V.
EDIT = {"fn": None, "calls": 0}


def _attention_with_edit(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    if scaling is None:
        scaling = query.size(-1) ** -0.5
    w = torch.matmul(query, key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        w = w + attention_mask
    w = torch.nn.functional.softmax(w, dim=-1)
    EDIT["calls"] += 1
    if EDIT["fn"] is not None:
        w = EDIT["fn"](module.layer_idx, w)
    out = torch.matmul(w.type(value.dtype), value).transpose(1, 2)
    return out, w


modeling_gpt2.eager_attention_forward = _attention_with_edit


# ---------------------------------------------------------------- loading
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "wikitext-2-raw-v1"


def load_wikitext(split="test"):
    """WikiText-2 (raw) lines: from data/ in this repository if present, else from the Hugging Face Hub."""
    local = DATA_DIR / f"{split}.parquet"
    if local.exists():
        return pd.read_parquet(local)["text"].tolist()
    return load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]


def load(device="cpu"):
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").to(device).eval()
    ids = tok("\n\n".join(load_wikitext("test")), return_tensors="pt").input_ids[0]
    return tok, model, ids


def windows(ids, n, count):
    """`count` non-overlapping windows of n tokens, spread evenly through the token stream."""
    starts = np.linspace(0, len(ids) - n, count).astype(int)
    if count > 1:
        assert np.diff(starts).min() >= n, "windows overlap"
    return torch.stack([ids[s:s + n] for s in starts])


# ---------------------------------------------------------------- matrices
@torch.no_grad()
def scores_and_attention(model, x, dtype=torch.float64):
    """S (scores, full n x n) and A (attention), shaped (L, H, n, n), on CPU. Also returns hidden states."""
    cfg = model.config
    H, d = cfg.n_head, cfg.n_embd // cfg.n_head
    dev = next(model.parameters()).device
    out = model(x.unsqueeze(0).to(dev), output_attentions=True, output_hidden_states=True)
    S = []
    for l, blk in enumerate(model.transformer.h):
        h = blk.ln_1(out.hidden_states[l])
        q, k, _ = blk.attn.c_attn(h).split(cfg.n_embd, dim=2)
        q = q.view(1, -1, H, d).transpose(1, 2)
        k = k.view(1, -1, H, d).transpose(1, 2)
        S.append((q @ k.transpose(-1, -2) / math.sqrt(d))[0])
    S = torch.stack(S).cpu().to(dtype)
    A = torch.stack([a[0] for a in out.attentions]).cpu().to(dtype)
    hidden = [h[0].cpu().to(dtype) for h in out.hidden_states]
    return S, A, hidden


def masked_softmax(S):
    n = S.shape[-1]
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
    return torch.softmax(S.masked_fill(~causal, float("-inf")), dim=-1)


def random_score_attention(S, gen):
    """Control: Gaussian scores with each head's own spread (std over the causal entries), then causal softmax."""
    n = S.shape[-1]
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool))
    sd = S[..., causal].std(-1)[..., None, None]
    return masked_softmax(torch.randn(S.shape, generator=gen, dtype=S.dtype) * sd)


def spectrum_stats(M, energy=0.90):
    """Singular values, k for `energy` of sum(sigma^2), and effective rank exp(entropy(sigma/sum sigma))."""
    s = torch.linalg.svdvals(M)
    e = s ** 2
    cum = e.cumsum(-1) / e.sum(-1, keepdim=True)
    k = (cum < energy).sum(-1) + 1
    p = s / s.sum(-1, keepdim=True)
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-300))).sum(-1))
    return s, k, erank


def effective_rank(M):
    return spectrum_stats(M)[2]


def dist_from_identical_rows(X):
    """||X - 1 mean_row^T||_F / ||X||_F : 0 exactly when every row (token) is the same vector (rank-1 collapse)."""
    return (X - X.mean(-2, keepdim=True)).norm(dim=(-2, -1)) / X.norm(dim=(-2, -1))


# ---------------------------------------------------------------- low-rank edits for E4
def _svd(W):
    """SVD in 32-bit, falling back to 64-bit on the rare batch where LAPACK fails to converge."""
    try:
        return torch.linalg.svd(W, full_matrices=False)
    except torch.linalg.LinAlgError:
        U, s, Vh = torch.linalg.svd(W.double(), full_matrices=False)
        return U.float(), s.float(), Vh.float()


def _truncate(W, k):
    U, s, Vh = _svd(W)
    return (U[..., :k] * s[..., None, :k]) @ Vh[..., :k, :]


def make_rank_k_edit(k, layers=None, keep_sink=False, remask=True):
    """Replace A by its best rank-k approximation (Eckart-Young).
    keep_sink: keep column 0 (attention to the first token) exactly, truncate the rest.
    remask: zero the upper triangle again so no token sees the future (False = invalid, for the leak control)."""
    def fn(layer, w):
        if layers is not None and layer not in layers:
            return w
        W = w.float().cpu()
        if keep_sink:
            W = torch.cat([W[..., :1], _truncate(W[..., 1:], k)], dim=-1)
        else:
            W = _truncate(W, k)
        if remask:
            W = torch.tril(W)
        return W.to(w.device, w.dtype)
    return fn


def make_energy_edit(energy, keep_sink=False, log=None):
    """Per head, keep the fewest singular values that hold `energy` of the energy. Logs the k used."""
    def fn(layer, w):
        W = w.float().cpu()
        base = W[..., 1:] if keep_sink else W
        U, s, Vh = _svd(base)
        cum = (s ** 2).cumsum(-1) / (s ** 2).sum(-1, keepdim=True)
        k = (cum < energy).sum(-1) + 1                       # (B, H)
        keep = torch.arange(s.shape[-1]) < k[..., None]      # (B, H, r)
        R = (U * (s * keep)[..., None, :]) @ Vh
        W = torch.cat([W[..., :1], R], -1) if keep_sink else R
        if log is not None:
            log.append(k.float().mean().item())
        return torch.tril(W).to(w.device, w.dtype)
    return fn


@torch.no_grad()
def window_perplexity(model, wins, edit=None, batch=8):
    """Perplexity over non-overlapping windows (each window scored on its own), with an optional attention edit."""
    EDIT["fn"] = edit
    dev = next(model.parameters()).device
    nll, count = 0.0, 0
    try:
        for i in range(0, len(wins), batch):
            x = wins[i:i + batch].to(dev)
            loss = model(x, labels=x).loss.item()
            n = x.shape[0] * (x.shape[1] - 1)
            nll += loss * n
            count += n
    finally:
        EDIT["fn"] = None
    return math.exp(nll / count)
