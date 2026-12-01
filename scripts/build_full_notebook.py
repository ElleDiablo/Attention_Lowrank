"""Builds attention_lowrank_full.ipynb: every experiment of Proposal C (E1-E5).

Heavy results are cached in results/*.csv, so re-running the notebook after the first time takes a few minutes.
Delete results/ (or set RECOMPUTE = True) to recompute from scratch (about 1 hour on an M1 laptop CPU).

Run from the repository root:
      python scripts/build_full_notebook.py
      jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/attention_lowrank_full.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# =====================================================================================================  intro
md(r"""
# Is Attention Low-Rank? Measuring it in GPT-2

**Proposal C, AI 211 (Computational Linear Algebra for AI).** Real model (GPT-2 small), real text (WikiText-2).

**The problem in plain words.** In a transformer, every word looks back at every earlier word and decides how much
attention to pay to it. Those decisions form a square table, the *attention matrix* $A$: one row and one column per
token. For a 1,024-token text that is about a million numbers, in each of GPT-2's 144 heads.

**Why it matters.** If those tables are really built from a few patterns (they are *low-rank*), attention could be
stored and computed far more cheaply. That is the bet behind Linformer and other "efficient attention" methods for long
documents. But the bet has to be checked on a real model, on real text, and the check has to ask the right
question: not only "is the matrix nearly low-rank?" but also "does the model still work if we make it low-rank?"

**Research questions and where they are answered**

| | Question | Experiment | Course link (Larson) |
|---|---|---|---|
| RQ0 | What can we prove before looking at data? | Three facts | rank of a product (4.6), triangular determinants (3.1), eigenvalues of triangular matrices (7.1) |
| RQ1 | How fast do singular values decay, head by head? | **E1** spectral survey | singular values = √eigenvalues of $A^\top A$ (7.3) |
| RQ2 | Does softmax add rank? Is the low rank just the "attention sink"? | **E2**, **E2b** | rank is unchanged by invertible diagonal scaling (4.6) |
| RQ3 | Does rank stay flat as the text gets longer (Linformer's claim)? | **E3** length scaling | |
| RQ4 | Does the model still predict well with rank-$k$ attention? | **E4** low-rank replacement | best rank-$k$ approximation (Eckart–Young) |
| RQ5 | Does stacking attention layers collapse all tokens to one vector? | **E5** rank collapse | Markov chains and steady states (2.5), power method (10.3) |

The SVD is not in the lectures. We only use one fact about it: the singular values of $A$ are the square roots of the
eigenvalues of the symmetric matrix $A^\top A$ (orthogonal diagonalisation, 7.3). "A few big singular values" means
"a few directions carry most of $A$".
""")

code(r"""
import math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent   # works from the repo root or notebooks/
sys.path.insert(0, str(ROOT / "src"))
import lowrank_lib as lr

torch.manual_seed(0)
torch.set_num_threads(8)
RECOMPUTE = False                 # True = ignore cached results and recompute everything
N_TOK, N_PASSAGES, ENERGY = 256, 50, 0.90

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
RES = ROOT / "results"; RES.mkdir(exist_ok=True)

INK, MUTED, ACCENT, WARM, GOOD = "#1f2a44", "#8a93a6", "#2f6fdb", "#e07a2f", "#2a9d6f"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10, "legend.frameon": False})

def cached(name, compute):
    # Load results/<name>.csv if it exists, otherwise compute it and save it.
    f = RES / f"{name}.csv"
    if f.exists() and not RECOMPUTE:
        return pd.read_csv(f)
    t0 = time.time()
    df = compute()
    df.to_csv(f, index=False)
    print(f"computed {name} in {time.time() - t0:.0f} s")
    return df

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.show()
""")

# =====================================================================================================  1 setup
md(r"""
## 1. Model, data and baseline

* **Model:** GPT-2 small (124M parameters): 12 layers × 12 heads = **144 heads**, head size $d = 64$.
* **Data:** WikiText-2 (raw) test split: real Wikipedia articles, about 288k GPT-2 tokens. Loaded from `data/wikitext-2-raw-v1/` in this repository.
* **Passages:** for E1, E2 and E5, 50 non-overlapping 256-token windows spread evenly through the test set.

**Baseline perplexity** ("how many words the model is choosing between, on average"; lower is better), with the
standard sliding-window recipe (1,024 tokens of context, stride 512) from the Hugging Face documentation. For reference, the GPT-2 paper reports 29.41 for this model size under its own non-overlapping, detokenized protocol, so the two numbers are not directly comparable.
""")

code(r"""
tok, model, ids = lr.load("cpu")
L, H = model.config.n_layer, model.config.n_head
D_HEAD = model.config.n_embd // H
passages = lr.windows(ids, N_TOK, N_PASSAGES)
print(f"{L} layers x {H} heads, head size {D_HEAD}; test split = {len(ids):,} tokens")
print("Passage 0 begins:", repr(tok.decode(passages[0][:40])))

@torch.no_grad()
def sliding_perplexity(ids, max_len=1024, stride=512):
    nll, count, prev_end = 0.0, 0, 0
    for begin in range(0, len(ids), stride):
        end = min(begin + max_len, len(ids))
        x = ids[begin:end].unsqueeze(0)
        y = x.clone(); y[:, : -(end - prev_end)] = -100
        n = (y[:, 1:] != -100).sum().item()
        nll += model(x, labels=y).loss.item() * n; count += n; prev_end = end
        if end == len(ids):
            break
    return math.exp(nll / count)

BASELINE_PPL = cached("baseline_perplexity", lambda: pd.DataFrame({"ppl": [sliding_perplexity(ids)]}))["ppl"][0]
print(f"GPT-2 small, WikiText-2 test, sliding window: perplexity {BASELINE_PPL:.2f}")
""")

md(r"""
### Getting the matrices out

For head $h$ in layer $\ell$, GPT-2 computes queries $Q$ and keys $K$ (each $n \times 64$), then

$$S = \frac{QK^\top}{\sqrt{64}} \quad(\text{scores}), \qquad A = \operatorname{softmax}_\text{row}\big(S \text{ with the future masked out}\big) \quad(\text{attention}).$$

`lowrank_lib.scores_and_attention` rebuilds $S$ from GPT-2's own weights. Check: our softmax of $S$ matches GPT-2's $A$.
""")

code(r"""
S0, A0, _ = lr.scores_and_attention(model, passages[0])
print("max |our softmax(S) - GPT-2's A| =", f"{(lr.masked_softmax(S0) - A0).abs().max().item():.1e}")
""")

# =====================================================================================================  2 facts
md(r"""
## 2. RQ0: Three facts we can prove before looking at data

**Fact 1: the scores have rank at most 64 (Larson 4.6).** $S = QK^\top/8$ where $Q, K$ are $n\times 64$. The rank of
a product is at most the rank of each factor, so $\operatorname{rank}(S) \le 64$, although $S$ is $256\times256$.

**Fact 2: causal attention is *exactly* full rank (Larson 3.1).** $A$ is lower triangular (no looking ahead) and every
diagonal entry is positive (softmax never outputs 0). A triangular matrix's determinant is the product of its diagonal,
so $\det A > 0$ and $\operatorname{rank}(A) = n$. *So "attention is low-rank" is never exactly true; it can only be
approximately true.* Everything after this section measures "approximately".

**Fact 3: its eigenvalues are its diagonal (Larson 7.1).** For a triangular matrix, the eigenvalues are the diagonal
entries. Each row of $A$ sums to 1 (*row-stochastic*), and the first token can only look at itself, so $A_{11} = 1$.
""")

code(r"""
rank_S = torch.linalg.matrix_rank(S0, rtol=1e-5).flatten()   # GPT-2 runs in 32-bit floats: noise floor ~1e-8
s_A = torch.linalg.svdvals(A0)
diag = torch.diagonal(A0, dim1=-2, dim2=-1)
ev = torch.linalg.eigvals(A0[5, 1]).real.sort().values
pd.DataFrame({
    "Check": ["Fact 1: numerical rank of S, tolerance 1e-5 (all 144 heads)",
              "Fact 2: smallest diagonal entry of A",
              "Fact 2: log det A = sum of log diagonal (most negative head)",
              "Fact 2: smallest singular value of A (any head)",
              "Fact 3: row sums of A (max error)",
              "Fact 3: A[0,0] (all heads)",
              "Fact 3: max |sorted eigenvalues - sorted diagonal| (layer 5, head 1)"],
    "Value": [f"min {rank_S.min().item()}, max {rank_S.max().item()} (of n = {N_TOK})",
              f"{diag.min().item():.2e}  (> 0, so det A > 0)",
              f"{torch.log(diag).sum(-1).min().item():.1f}  (finite, so A is invertible)",
              f"{s_A.min().item():.2e}  (invertible, but very badly conditioned)",
              f"{(A0.sum(-1) - 1).abs().max().item():.1e}",
              f"{A0[..., 0, 0].min().item():.6f}",
              f"{(ev - diag[5, 1].sort().values).abs().max().item():.1e}"],
}).style.hide(axis="index")
""")

code(r"""
l, h = 5, 1
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
lim = S0[l, h].abs().quantile(0.99).item()
ax[0].imshow(S0[l, h], cmap="RdBu_r", vmin=-lim, vmax=lim)
ax[0].set(title=f"Scores S  (layer {l}, head {h})", xlabel="key token j", ylabel="query token i")
ax[1].imshow(A0[l, h] ** 0.5, cmap="Blues")
ax[1].set(title="Attention A  (√ for visibility)", xlabel="key token j")
sS, sA = torch.linalg.svdvals(S0[l, h]), torch.linalg.svdvals(A0[l, h])
ax[2].semilogy(np.arange(1, N_TOK + 1), (sS / sS[0]).clamp_min(1e-18), color=MUTED, lw=2, label="scores S")
ax[2].semilogy(np.arange(1, N_TOK + 1), sA / sA[0], color=ACCENT, lw=2, label="attention A")
ax[2].axvline(D_HEAD, color=WARM, ls="--", lw=1)
ax[2].text(D_HEAD + 6, 1e-13, "rank(S) ≤ 64:\nS drops to\nrounding noise", color=WARM, fontsize=9)
ax[2].set(title="Singular values (÷ largest)", xlabel="index i", ylim=(1e-18, 2)); ax[2].legend()
savefig("fact1_fact2_one_head")
""")

# =====================================================================================================  3 E1 + E2 data
md(r"""
## 3. E1: Spectral survey of all 144 heads (RQ1)

Two measures per head, on each of the 50 passages:

* **k90:** the fewest singular values holding 90% of the energy $\sum_i \sigma_i^2$ (out of $n = 256$).
* **Effective rank** (Roy & Vetterli, 2007): $\exp\!\big(-\sum_i p_i \log p_i\big)$ with $p_i = \sigma_i / \sum_j \sigma_j$.
  It equals $r$ for $r$ equal singular values and the rest zero, so it reads as a "soft" rank.

**Control (random-score baseline).** A causal softmax matrix has structure whatever goes in. To see what GPT-2
*learned*, we feed each head Gaussian random scores with the same spread as its real scores, and measure the same
numbers. Heads far below the baseline are low-rank because of learning.

The same loop also records the E2 and E2b measurements (section 4), so the expensive forward passes run once.
""")

code(r"""
def run_e1():
    gen = torch.Generator().manual_seed(0)
    rows, curves = [], {k: torch.zeros(L, H, N_TOK, dtype=torch.float64) for k in ("A", "rand")}
    for p_idx, x in enumerate(passages):
        S, A, _ = lr.scores_and_attention(model, x)
        A_rand = lr.random_score_attention(S, gen)
        sv_A, k_A, r_A = lr.spectrum_stats(A)
        sv_R, k_R, r_R = lr.spectrum_stats(A_rand)
        _, k_S, r_S = lr.spectrum_stats(S)
        _, k_Sc, r_Sc = lr.spectrum_stats(S - S.mean(-1, keepdim=True))     # E2b: per-row constant removed
        _, k_ns, r_ns = lr.spectrum_stats(A[..., 1:, 1:])                    # E2b: token 0 removed (no sink)
        curves["A"] += sv_A / sv_A[..., :1] / N_PASSAGES
        curves["rand"] += sv_R / sv_R[..., :1] / N_PASSAGES
        sink = A[..., 1:, 0].mean(-1)
        for l in range(L):
            for h in range(H):
                rows.append(dict(passage=p_idx, layer=l, head=h, sink=sink[l, h].item(),
                                 k90_A=k_A[l, h].item(), erank_A=r_A[l, h].item(),
                                 k90_rand=k_R[l, h].item(), erank_rand=r_R[l, h].item(),
                                 k90_S=k_S[l, h].item(), erank_S=r_S[l, h].item(),
                                 k90_Sc=k_Sc[l, h].item(), erank_Sc=r_Sc[l, h].item(),
                                 k90_nosink=k_ns[l, h].item(), erank_nosink=r_ns[l, h].item()))
    np.savez(RES / "e1_mean_singular_values.npz", A=curves["A"].numpy(), rand=curves["rand"].numpy())
    return pd.DataFrame(rows)

e1 = cached("e1_full_per_passage", run_e1)
curves = np.load(RES / "e1_mean_singular_values.npz")
head = e1.groupby(["layer", "head"]).mean(numeric_only=True).drop(columns="passage")
head.to_csv(RES / "e1_full_per_head.csv")
head[["k90_A", "k90_rand", "erank_A", "erank_rand"]].describe().loc[["mean", "25%", "50%", "75%", "min", "max"]].round(1)
""")

code(r"""
grid = head["k90_A"].unstack("head").values
fig, ax = plt.subplots(figsize=(7.5, 6.2))
im = ax.imshow(grid, cmap="viridis_r", vmin=1, vmax=N_TOK)
for l in range(L):
    for h in range(H):
        ax.text(h, l, f"{grid[l, h]:.0f}", ha="center", va="center", fontsize=7.5,
                color="black" if grid[l, h] < 0.45 * N_TOK else "white")
ax.set(xticks=range(H), yticks=range(L), xlabel="head", ylabel="layer",
       title=f"k90 of attention: singular values for 90% energy (of n = {N_TOK})")
fig.colorbar(im, ax=ax, shrink=0.8, label="k90 (lower = more low-rank)")
savefig("e1_k90_heatmap")
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
cmap = plt.get_cmap("plasma"); i = np.arange(1, N_TOK + 1)
for l in range(L):
    for h in range(H):
        ax[0].loglog(i, curves["A"][l, h], color=cmap(l / (L - 1)), lw=0.7, alpha=0.6)
ax[0].loglog(i, curves["rand"].mean((0, 1)), color="black", lw=2.2, ls="--", label="random-score baseline")
ax[0].set(title="Singular values of A, all 144 heads (÷ largest)", xlabel="index i", ylabel="σᵢ / σ₁", ylim=(1e-4, 1.1))
ax[0].legend(loc="lower left")
fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, L - 1)), ax=ax[0], label="layer")
bins = np.linspace(0, N_TOK, 33)
ax[1].hist(head["k90_rand"], bins=bins, color=MUTED, alpha=0.8, label="random-score baseline")
ax[1].hist(head["k90_A"], bins=bins, color=ACCENT, alpha=0.8, label="GPT-2 heads")
ax[1].set(title="k90 per head (mean over 50 passages)", xlabel="k90", ylabel="number of heads"); ax[1].legend()
savefig("e1_decay_and_k90_hist")
""")

# =====================================================================================================  4 E2 / E2b
md(r"""
## 4. E2 and E2b: Softmax, and the "attention sink" (RQ2)

**E2.** The scores $S$ have rank at most 64 (Fact 1). Softmax acts entry by entry, and a nonlinear function of a
low-rank matrix is usually *not* low-rank (Bhojanapalli et al., 2020). Dividing each row by its sum is multiplying by
an invertible diagonal matrix, which does not change rank (Larson 4.6). So any change comes from the exponential
and the mask.

**E2b.** Two suspicions to test:

1. *The sink.* Many heads send most of their attention to token 0. Then most rows of $A$ look like
   $(1, 0, 0, \dots)$, which is nearly rank 1. We re-measure on $A$ with token 0 removed (rows and columns 1 to $n-1$).
2. *Wasted rank in $S$.* Softmax ignores a constant added to a whole row, so part of $S$ does nothing. We re-measure
   $S$ with each row's mean subtracted (this leaves $A$ exactly unchanged).
""")

code(r"""
fig, ax = plt.subplots(figsize=(6.5, 4.3))
sc = ax.scatter(head["sink"], head["k90_A"], c=head.index.get_level_values("layer"), cmap="plasma", s=28)
ax.axhline(head["k90_rand"].mean(), color=MUTED, ls="--", lw=1)
ax.text(0.98, head["k90_rand"].mean() + 4, "random-score baseline", ha="right", color=MUTED,
        transform=ax.get_yaxis_transform())
ax.set(xlabel="average attention to token 0 (the 'sink')", ylabel="k90 of A",
       title="Heads that dump attention on token 0 look low-rank")
fig.colorbar(sc, label="layer")
savefig("e2b_sink_vs_k90")
print("Spearman correlation (sink, k90):", round(head["sink"].corr(head["k90_A"], method="spearman"), 3))
""")

code(r"""
by_layer = head.groupby("layer")[["erank_S", "erank_Sc", "erank_A", "erank_nosink", "erank_rand",
                                  "k90_A", "k90_nosink", "k90_rand"]].mean()
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
x = np.arange(L); w = 0.2
ax[0].bar(x - 1.5 * w, by_layer["erank_S"], w, color="#c9ced8", label="scores S")
ax[0].bar(x - 0.5 * w, by_layer["erank_Sc"], w, color=MUTED, label="scores S, row means removed")
ax[0].bar(x + 0.5 * w, by_layer["erank_A"], w, color=ACCENT, label="attention A")
ax[0].bar(x + 1.5 * w, by_layer["erank_nosink"], w, color=WARM, label="attention A, token 0 removed")
ax[0].plot(x, by_layer["erank_rand"], color="black", ls="--", marker="_", ms=14, lw=1, label="random-score baseline (A)")
ax[0].axhline(D_HEAD, color=MUTED, ls=":", lw=1)
ax[0].set(xticks=x, xlabel="layer", ylabel="effective rank (mean over heads)", title="E2 / E2b: effective rank by layer")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=9)

ax[1].scatter(head["k90_A"], head["k90_nosink"], c=head.index.get_level_values("layer"), cmap="plasma", s=26)
ax[1].plot([1, N_TOK], [1, N_TOK], color=MUTED, ls="--", lw=1)
ax[1].set(xscale="log", yscale="log", xlabel="k90 of A", ylabel="k90 of A with token 0 removed",
          title="E2b: removing the sink, head by head")
savefig("e2_e2b_softmax_and_sink")

print(f"Softmax raised effective rank in {(head['erank_A'] > head['erank_S']).mean():.0%} of heads "
      f"(median ratio {(head['erank_A'] / head['erank_S']).median():.1f}x)")
print(f"Removing row means from S: median effective rank {head['erank_S'].median():.1f} -> {head['erank_Sc'].median():.1f}")
print(f"Removing token 0 from A: median k90 {head['k90_A'].median():.0f} -> {head['k90_nosink'].median():.0f}, "
      f"median effective rank {head['erank_A'].median():.0f} -> {head['erank_nosink'].median():.0f} "
      f"(random baseline k90 {head['k90_rand'].median():.0f})")
""")

# =====================================================================================================  5 E3
md(r"""
## 5. E3: Does rank stay flat as the text gets longer? (RQ3)

**Linformer's claim** (Wang et al., 2020): attention can be approximated with a fixed rank $k$ that does not grow
with the sequence length $n$. If that is true, k90 and effective rank should level off as $n$ grows. If they grow in
proportion to $n$, any fixed-rank shortcut will eventually break.

We measure 20 passages at each of $n$ = 64, 128, 256, 512 and 1,024 tokens (GPT-2's maximum), in 32-bit precision.
""")

code(r"""
E3_LENGTHS, E3_PASSAGES = [64, 128, 256, 512, 1024], 20

def run_e3():
    gen = torch.Generator().manual_seed(1)
    rows = []
    for n in E3_LENGTHS:
        for p_idx, x in enumerate(lr.windows(ids, n, E3_PASSAGES)):
            S, A, _ = lr.scores_and_attention(model, x, dtype=torch.float32)
            _, k_A, r_A = lr.spectrum_stats(A)
            _, k_R, r_R = lr.spectrum_stats(lr.random_score_attention(S, gen))
            _, k_N, r_N = lr.spectrum_stats(A[..., 1:, 1:])
            for l in range(L):
                for h in range(H):
                    rows.append(dict(n=n, passage=p_idx, layer=l, head=h,
                                     k90_A=k_A[l, h].item(), erank_A=r_A[l, h].item(),
                                     k90_rand=k_R[l, h].item(), erank_rand=r_R[l, h].item(),
                                     k90_nosink=k_N[l, h].item(), erank_nosink=r_N[l, h].item()))
    return pd.DataFrame(rows)

e3 = cached("e3_length_scaling", run_e3)
e3["group"] = np.where(e3["layer"] <= 4, "layers 0-4", "layers 5-11")
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
for metric, a, title in [("erank", ax[0], "Effective rank"), ("k90", ax[1], "k90 (90% energy)")]:
    for col, colour, label in [(f"{metric}_rand", "black", "random-score baseline"),
                               (f"{metric}_nosink", WARM, "A, token 0 removed (all layers)")]:
        m = e3.groupby("n")[col].median()
        a.plot(m.index, m.values, color=colour, ls="--", marker="o", ms=4, label=label)
    for grp, colour in [("layers 0-4", ACCENT), ("layers 5-11", "#7b4fc9")]:
        g = e3[e3["group"] == grp].groupby("n")[f"{metric}_A"]
        a.plot(g.median().index, g.median().values, color=colour, marker="o", lw=2, label=f"A, {grp} (median)")
        a.fill_between(g.median().index, g.quantile(0.25).values, g.quantile(0.75).values, color=colour, alpha=0.15)
    a.plot(E3_LENGTHS, E3_LENGTHS, color=MUTED, ls=":", lw=1, label="= n (full rank)")
    a.set(xscale="log", yscale="log", xticks=E3_LENGTHS, xticklabels=E3_LENGTHS, xlabel="sequence length n",
          ylabel=f"{title} (median over heads, passages)", title=f"E3: {title} vs. length")
ax[0].legend(fontsize=8.5, loc="upper left")
savefig("e3_length_scaling")

# Growth exponent: fit log(metric) = a + b log(n). b = 0 is Linformer's "flat"; b = 1 is "grows like n".
def slope(df, col):
    m = df.groupby("n")[col].median()
    return np.polyfit(np.log(m.index), np.log(m.values), 1)[0]
exps = pd.DataFrame({grp: {col: slope(e3[e3["group"] == grp], col) for col in
                           ["erank_A", "k90_A", "erank_nosink", "k90_nosink", "erank_rand", "k90_rand"]}
                     for grp in ["layers 0-4", "layers 5-11"]}).round(2)
exps.index.name = "growth exponent b (metric ~ n^b)"
exps
""")

# =====================================================================================================  6 E4
md(r"""
## 6. E4: Does the model still work with rank-$k$ attention? (RQ4)

E1 measured energy. The question that matters is whether GPT-2 still predicts text when its attention is replaced by a
low-rank version. Inside the forward pass we replace each head's $A$ by its **best rank-$k$ approximation**
(Eckart–Young: keep the top $k$ singular values) and measure perplexity.

**One catch, from Fact 2.** A rank-$k$ approximation of a lower-triangular matrix is no longer lower triangular: it
puts weight on *future* tokens, so the model could peek at the word it is supposed to predict. A valid version must
zero the upper triangle again (`remask`). That re-masking pushes the rank back up, which is exactly Fact 2 at work.
We also run the invalid "peeking" version once, as a control, to show how much the leak would flatter the result.

**Variants**

| Variant | What is replaced |
|---|---|
| rank $k$, all heads | every head, $k$ = 1 to 192 |
| rank $k$ + exact sink | column 0 kept exactly, the rest truncated to rank $k$ |
| peeking control (invalid) | rank $k$ without re-masking |
| energy-adaptive | each head keeps the fewest singular values holding 90%, 99% or 99.9% of its energy |
| one layer at a time | rank 8 in a single layer, the other 11 untouched |

Perplexity here is measured on 64 non-overlapping 256-token windows (16k tokens), each scored on its own. With only 256
tokens of context the baseline is higher than the sliding-window figure in section 1; all variants use the same windows.
""")

code(r"""
E4_WINDOWS = lr.windows(ids, 256, 64)
E4_KS = [1, 2, 4, 8, 16, 32, 64, 128, 192]

def run_e4():
    rows = [dict(variant="baseline", k=256, layer=-1, mean_k=256,
                 ppl=lr.window_perplexity(model, E4_WINDOWS))]
    for k in E4_KS:
        rows.append(dict(variant="rank k", k=k, layer=-1, mean_k=k,
                         ppl=lr.window_perplexity(model, E4_WINDOWS, lr.make_rank_k_edit(k))))
        rows.append(dict(variant="rank k + exact sink", k=k, layer=-1, mean_k=k + 1,
                         ppl=lr.window_perplexity(model, E4_WINDOWS, lr.make_rank_k_edit(k, keep_sink=True))))
        if k <= 64:
            rows.append(dict(variant="peeking control (invalid)", k=k, layer=-1, mean_k=k,
                             ppl=lr.window_perplexity(model, E4_WINDOWS, lr.make_rank_k_edit(k, remask=False))))
    for e in [0.90, 0.99, 0.999]:
        log = []
        p = lr.window_perplexity(model, E4_WINDOWS, lr.make_energy_edit(e, log=log))
        rows.append(dict(variant=f"energy {e:g}", k=-1, layer=-1, mean_k=float(np.mean(log)), ppl=p))
    for layer in range(L):
        rows.append(dict(variant="rank 8, one layer", k=8, layer=layer, mean_k=8,
                         ppl=lr.window_perplexity(model, E4_WINDOWS, lr.make_rank_k_edit(8, layers={layer}))))
    return pd.DataFrame(rows)

e4 = cached("e4_low_rank_replacement", run_e4)
E4_BASE = e4.loc[e4.variant == "baseline", "ppl"].item()
e4["ppl_ratio"] = e4["ppl"] / E4_BASE
print(f"Baseline on the E4 windows: perplexity {E4_BASE:.2f}")
e4[e4.variant.str.startswith("energy")][["variant", "mean_k", "ppl", "ppl_ratio"]].round(2)
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
styles = {"rank k": (ACCENT, "-", "o"), "rank k + exact sink": (WARM, "-", "s"),
          "peeking control (invalid)": (MUTED, "--", "x")}
for v, (c, ls, mk) in styles.items():
    d = e4[e4.variant == v].sort_values("k")
    ax[0].plot(d["mean_k"], d["ppl_ratio"], color=c, ls=ls, marker=mk, lw=2, ms=5, label=v)
en = e4[e4.variant.str.startswith("energy")]
ax[0].scatter(en["mean_k"], en["ppl_ratio"], color=GOOD, s=60, zorder=5, marker="D", label="energy-adaptive (90/99/99.9%)")
for _, r in en.iterrows():
    ax[0].annotate(r["variant"].replace("energy ", "") , (r["mean_k"], r["ppl_ratio"]), textcoords="offset points",
                   xytext=(6, 4), color=GOOD, fontsize=8.5)
ax[0].axhline(1, color="black", lw=1); ax[0].axhline(1.05, color="black", lw=0.8, ls=":")
ax[0].text(1.05, 1.06, "+5%", fontsize=8.5)
ax[0].set(xscale="log", yscale="log", xlabel="rank k kept per head (mean, of 256)",
          ylabel="perplexity ÷ baseline", title="E4: perplexity with rank-k attention in every head")
ax[0].legend(fontsize=8.5)

one = e4[e4.variant == "rank 8, one layer"].set_index("layer")
erank_layer = head.groupby("layer")["erank_A"].mean()
bars = ax[1].bar(one.index, one["ppl_ratio"] - 1, color=plt.get_cmap("plasma")(one.index / (L - 1)))
ax[1].set(xticks=range(L), xlabel="layer compressed to rank 8 (others untouched)",
          ylabel="perplexity increase (fraction)", title="E4: which layers tolerate rank 8?")
savefig("e4_low_rank_replacement")

rho = pd.Series(one["ppl_ratio"].values).corr(pd.Series(erank_layer.values), method="spearman")
print(f"Spearman correlation between a layer's effective rank (E1) and its damage at rank 8: {rho:.2f}")
""")

# =====================================================================================================  7 E5
md(r"""
## 7. E5: Rank collapse through depth (RQ5)

**Plain words.** Each attention layer replaces every token's vector with a weighted average of earlier tokens' vectors.
Averages of averages become more and more alike; repeat enough times and every token holds the *same* vector, a
rank-1 matrix of token representations (Dong et al., 2021: "attention is not all you need").

**Course link: Markov chains (Larson 2.5) and the power method (10.3).** An attention matrix is a stochastic matrix
(Larson's are column-stochastic; ours are their transposes). Multiplying many stochastic matrices is running a
Markov chain; its rows converge to a steady state. Here token 0 attends only to itself ($A_{11} = 1$), so it is an
**absorbing state**: in the limit every token ends up copying token 0. This is the same convergence the power method uses.

**Three paths, starting from the same token embeddings $X_0$** ($n \times 768$), using GPT-2's real attention
matrices averaged over heads, $\bar A_\ell$:

* **attention only:** $X_{\ell+1} = \bar A_\ell X_\ell$
* **attention + residual:** $X_{\ell+1} = \tfrac12 (I + \bar A_\ell) X_\ell$ (still stochastic, but each token keeps half of itself)
* **real GPT-2:** the actual hidden states (residuals, MLPs and layer norms included)

To see the long run, the attention-only paths are continued for 48 layers by cycling through GPT-2's 12 layers.
We measure the **distance from collapse** $\lVert X - \mathbf{1}\bar{x}^\top \rVert_F / \lVert X \rVert_F$, which is 0
exactly when every token holds the same vector.
""")

code(r"""
E5_PASSAGES, E5_DEPTH = 20, 48

def run_e5():
    rows = []
    for p_idx, x in enumerate(passages[:E5_PASSAGES]):
        _, A, hidden = lr.scores_and_attention(model, x)
        Abar = A.mean(1)                                # (L, n, n): head-averaged attention per layer
        I = torch.eye(Abar.shape[-1], dtype=Abar.dtype)
        X_att, X_res = hidden[0].clone(), hidden[0].clone()
        for depth in range(E5_DEPTH + 1):
            rows.append(dict(passage=p_idx, depth=depth, path="attention only",
                             dist=lr.dist_from_identical_rows(X_att).item(), erank=lr.effective_rank(X_att).item()))
            rows.append(dict(passage=p_idx, depth=depth, path="attention + residual",
                             dist=lr.dist_from_identical_rows(X_res).item(), erank=lr.effective_rank(X_res).item()))
            if depth <= L:
                rows.append(dict(passage=p_idx, depth=depth, path="real GPT-2",
                                 dist=lr.dist_from_identical_rows(hidden[depth]).item(),
                                 erank=lr.effective_rank(hidden[depth]).item()))
            M = Abar[depth % L]
            X_att = M @ X_att
            X_res = 0.5 * (I + M) @ X_res
    return pd.DataFrame(rows)

e5 = cached("e5_rank_collapse", run_e5)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
colours = {"attention only": WARM, "attention + residual": ACCENT, "real GPT-2": INK}
for path, c in colours.items():
    g = e5[e5.path == path].groupby("depth")
    for a, col in [(ax[0], "dist"), (ax[1], "erank")]:
        a.plot(g[col].median().index, g[col].median().values, color=c, lw=2, marker="o", ms=3, label=path)
        a.fill_between(g[col].median().index, g[col].quantile(0.25), g[col].quantile(0.75), color=c, alpha=0.15)
for a in ax:
    a.axvline(L, color=MUTED, ls=":", lw=1); a.text(L + 0.5, a.get_ylim()[1] * 0.9 if a is ax[1] else 0.5, "GPT-2 depth", color=MUTED, fontsize=8.5)
ax[0].set(yscale="log", xlabel="layer (depth)", ylabel="distance from collapse", title="E5: how far tokens are from all being equal")
ax[1].set(yscale="log", xlabel="layer (depth)", ylabel="effective rank of token matrix X", title="E5: effective rank of the token representations")
ax[0].legend()
savefig("e5_rank_collapse")

tab = e5[e5.depth.isin([0, 1, 2, 4, 12, 24, 48])].groupby(["path", "depth"])["dist"].median().unstack("depth")
tab.style.format("{:.1e}").set_caption("Median distance from collapse")
""")

# =====================================================================================================  8 summary
md(r"""
## 8. Results in numbers

Every number quoted in the conclusions is printed here, so the text can be checked against a fresh run.
""")

code(r"""
r = {}
r["baseline_ppl"] = BASELINE_PPL
r["k90_median"], r["k90_rand_median"] = head["k90_A"].median(), head["k90_rand"].median()
r["erank_median"], r["erank_rand_median"] = head["erank_A"].median(), head["erank_rand"].median()
r["heads_k90_lt_10pct"] = int((head["k90_A"] < 0.1 * N_TOK).sum())
r["sink_spearman"] = head["sink"].corr(head["k90_A"], method="spearman")
r["k90_nosink_median"], r["erank_nosink_median"] = head["k90_nosink"].median(), head["erank_nosink"].median()
r["softmax_up_frac"] = (head["erank_A"] > head["erank_S"]).mean()
r["softmax_ratio"] = (head["erank_A"] / head["erank_S"]).median()
r["erank_S_median"], r["erank_Sc_median"] = head["erank_S"].median(), head["erank_Sc"].median()
for grp in ["layers 0-4", "layers 5-11"]:
    r[f"e3_exp_erank_{grp}"] = exps.loc["erank_A", grp]
    r[f"e3_exp_erank_nosink_{grp}"] = exps.loc["erank_nosink", grp]
r["e4_base"] = E4_BASE
rk = e4[e4.variant == "rank k"].set_index("k")["ppl_ratio"]
rs = e4[e4.variant == "rank k + exact sink"].set_index("k")["ppl_ratio"]
pk = e4[e4.variant == "peeking control (invalid)"].set_index("k")["ppl_ratio"]
for k in [1, 8, 32, 64, 128, 192]:
    r[f"e4_rank{k}_ratio"] = rk[k]
r["e4_min_k_within_5pct"] = rk[rk <= 1.05].index.min() if (rk <= 1.05).any() else None
r["e4_sink8_ratio"], r["e4_peek8_ratio"] = rs[8], pk[8]
for _, row in e4[e4.variant.str.startswith("energy")].iterrows():
    r[f"e4_{row.variant}_k"], r[f"e4_{row.variant}_ratio"] = row.mean_k, row.ppl_ratio
r["e4_layer_rho"] = rho
r["e4_worst_layer"] = int(one["ppl_ratio"].idxmax()); r["e4_worst_layer_ratio"] = one["ppl_ratio"].max()
r["e4_best_layer"] = int(one["ppl_ratio"].idxmin()); r["e4_best_layer_ratio"] = one["ppl_ratio"].min()
med = e5.groupby(["path", "depth"])["dist"].median()
for p in ["attention only", "attention + residual"]:
    r[f"e5_{p}_d12"], r[f"e5_{p}_d48"] = med[(p, 12)], med[(p, 48)]
r["e5_real_d0"], r["e5_real_d12"] = med[("real GPT-2", 0)], med[("real GPT-2", 12)]
pd.Series(r, name="value").to_frame().style.format(lambda v: f"{v:.4g}" if isinstance(v, float) else str(v))
""")

md(r"""
## 9. Conclusions

*(Written from the numbers in section 8.)*

**One-sentence answer.** GPT-2's attention *looks* extremely low-rank by the usual energy measure, but that is mostly
one pattern (attending to token 0); the rest of attention is high-rank, its rank grows with text length, and the model
needs about half of all singular values (k = 128 of 256) to stay within 5% of its normal perplexity.

| RQ | Finding | Evidence |
|---|---|---|
| RQ0 | The theory holds exactly on real data: scores have rank 64; causal attention is invertible, with eigenvalues equal to its diagonal. But its smallest singular value is about 10⁻²¹, so "exactly full rank" and "numerically almost singular" are both true. | Section 2 table, Fact 1/2 figure |
| RQ1 | By energy, attention is very low-rank: the median head needs **3 of 256** singular values for 90% energy (random scores: 73), and 101 of 144 heads need fewer than 26. By effective rank the median head is **65**, about half the random baseline (137). Layers 0–4 are near random; layers 5–11 are far below it. | `e1_k90_heatmap`, `e1_decay_and_k90_hist` |
| RQ2 | Softmax **adds** rank: effective rank rose in 90% of heads, by a median **4.5×** over the scores. The low rank is mostly the **attention sink** (Spearman −0.76 between sink strength and k90). With token 0 removed, median k90 jumps from **3 to 40** and effective rank from **65 to 113**. | `e2b_sink_vs_k90`, `e2_e2b_softmax_and_sink` |
| RQ3 | Linformer's "rank stays flat" claim **does not hold** for GPT-2. Effective rank grows almost exactly in proportion to length (exponent ≈ 1.0 in both layer groups, with and without the sink). The only flat curve is k90 = 1 in layers 5–11, which is the sink again. | `e3_length_scaling` |
| RQ4 | Low energy is **not** low importance. Keeping 90% of each head's energy (26 singular values on average) makes perplexity **2.9×** worse; 99% (70 values) costs +8%; 99.9% (124 values) costs +0.7%. A fixed rank needs k = 128 to stay within 5%. Rank 8 costs only 1–6% in any *single* layer, but 5.2× when all 12 layers are compressed: errors compound through depth. | `e4_low_rank_replacement` |
| RQ5 | Attention alone collapses tokens to a single vector, as the Markov-chain view predicts: after 12 layers the distance from collapse is 10⁻⁴ with attention only and 2×10⁻² with residuals. Residual connections slow the collapse but do not stop it (5×10⁻⁷ at depth 48). Real GPT-2 stays far from collapse (0.35 at the output), so its MLPs and layer norms are doing real work. | `e5_rank_collapse` |

**What surprised us**

1. *The sink dominates every energy-based measure.* A single column (attention to token 0) makes most heads look rank 1.
   Any claim that "attention is low-rank" should say whether it survives removing that column. Here it does not.
2. *Keeping the sink exact barely helps E4.* It helps only at ranks 1–2 (18× instead of 23× at k = 1) and is slightly
   worse from k = 4 on, because plain rank-k already spends its first singular value on the sink.
3. *The "peeking" control is not uniformly better.* Leaving the future unmasked helps at ranks 4–8 but hurts at 1–2
   and 16–64, so a leaked low-rank approximation is not just a cheat; it is also a differently wrong matrix.

**How this connects to the course**

* Rank of a product (4.6) gives Fact 1; the triangular determinant (3.1) gives Fact 2. Together they explain why
  "low-rank attention" is a statement about singular value *decay*, not about rank itself.
* Singular values come from orthogonally diagonalising $A^\top A$ (7.3); Eckart–Young turns them into the best rank-k
  approximation used in E4.
* E5 is a Markov chain (2.5) with token 0 as an absorbing state, converging like the power method (10.3).

**Limitations**

* One model (GPT-2 small, 124M) and one corpus (WikiText-2). Larger models may behave differently.
* E4 truncates attention *after the fact*, with no retraining. Linformer learns its projections during training, so
  our result says the trained GPT-2 cannot simply be truncated, not that a low-rank model cannot be trained.
* E4 uses 256-token windows (baseline perplexity 44.2 rather than 25.17) to keep about 1,500 SVD-in-the-loop runs
  affordable on a laptop.
* After truncation we re-mask but do not renormalise rows, so rows no longer sum exactly to 1.
* E5 uses head-averaged attention matrices and a simplified residual $\tfrac12(I + \bar A)$; it isolates the attention
  mechanism, not GPT-2's full layer. The attention-only curve flattens near 10⁻⁸ because the attention matrices come
  from 32-bit arithmetic. The last real-GPT-2 point includes the final layer norm.

**Possible extensions:** repeat E1 and E4 on GPT-2 medium; renormalise rows after truncation; train a small model with
a low-rank attention constraint, to compare "truncate after training" with "low-rank from the start".
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}})
from pathlib import Path as _P
_out = _P(__file__).resolve().parents[1] / "notebooks" / "attention_lowrank_full.ipynb"
nbf.write(nb, _out)
print("wrote", _out)
