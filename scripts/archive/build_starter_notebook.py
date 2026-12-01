"""Builds attention_lowrank_starter.ipynb (Proposal C: Is Attention Low-Rank?).

Run:  .venv/bin/python build_notebook.py
Then: .venv/bin/jupyter nbconvert --to notebook --execute --inplace attention_lowrank_starter.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Is Attention Low-Rank? Starter notebook (Proposal C)

**The problem in plain words.** In a transformer, every word looks at every earlier word and decides how much to pay
attention to it. Those decisions form a square table, the *attention matrix* $A$, with one row and one column per token.
For a 1,024-token text that is about a million numbers per head, and GPT-2 small has 144 heads.

**Why it matters.** If most of those tables are really built from a handful of patterns (they are *low-rank*), we can
store and compute them far more cheaply. That is the bet behind Linformer and other "efficient attention" methods used
to run long documents. But nobody promises the bet holds for a real model on real text. This notebook checks it.

**What this notebook does**

| Section | Question | Course link (Larson) |
|---|---|---|
| 1 | Load GPT-2 small and real text (WikiText-2), and record a baseline perplexity | |
| 2 | Three facts we can prove before looking at data | rank (Ch. 4), triangular determinants (Ch. 3), eigenvalues (Ch. 7) |
| 3 | **E1** How fast do the singular values of each head decay? | orthogonal diagonalisation of $A^\top A$ (Ch. 7.3) |
| 4 | **E2** Does softmax make the matrix *more* or *less* low-rank? | rank of a product (Ch. 4) |
| 5 | What we found and what comes next (E3–E5) | |

The SVD is not in the lectures. Here we only use one fact: the singular values of $A$ are the square roots of the
eigenvalues of the symmetric matrix $A^\top A$ (Ch. 7.3), so "how many big singular values" means "how many directions
carry most of $A$".
""")

code(r"""
import math, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from datasets import load_dataset

torch.manual_seed(0)
N_TOK = 256          # tokens per passage (E3 will vary this)
N_PASSAGES = 50      # passages from the WikiText-2 test split
ENERGY = 0.90        # "k90" = how many singular values hold 90% of the energy
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

FIG = Path("figures"); FIG.mkdir(exist_ok=True)
RES = Path("results"); RES.mkdir(exist_ok=True)

INK, MUTED, ACCENT, WARM = "#1f2a44", "#8a93a6", "#2f6fdb", "#e07a2f"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})
""")

md(r"""
## 1. Model, data and a baseline

* **Model:** GPT-2 small (124M parameters): 12 layers × 12 heads = **144 heads**, head size $d = 64$.
* **Data:** WikiText-2 (raw) test split: real Wikipedia articles, about 288k GPT-2 tokens.
* **Passages:** 50 non-overlapping 256-token windows spread evenly through the test set.

The baseline perplexity is the number E4 will compare against once we replace attention with a low-rank version.
Lower is better; perplexity is "how many words the model is choosing between, on average".
""")

code(r"""
tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").to(DEVICE).eval()
L, H = model.config.n_layer, model.config.n_head
D_HEAD = model.config.n_embd // H

test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
ids = tok("\n\n".join(test["text"]), return_tensors="pt").input_ids[0]

starts = np.linspace(0, len(ids) - N_TOK, N_PASSAGES).astype(int)
passages = torch.stack([ids[s:s + N_TOK] for s in starts])
print(f"{L} layers x {H} heads, head size {D_HEAD}; test split = {len(ids):,} tokens")
print("Passage 0 begins:", repr(tok.decode(passages[0][:40])))
""")

code(r"""
@torch.no_grad()
def perplexity(model, ids, max_len=1024, stride=512):
    # Sliding-window perplexity (the Hugging Face recipe): each token is scored once, with up to 1,024 tokens of context.
    nll, count, prev_end = 0.0, 0, 0
    for begin in range(0, len(ids), stride):
        end = min(begin + max_len, len(ids))
        x = ids[begin:end].unsqueeze(0).to(DEVICE)
        y = x.clone()
        y[:, : -(end - prev_end)] = -100          # only score tokens not scored before
        n = (y[:, 1:] != -100).sum().item()
        nll += model(x, labels=y).loss.item() * n
        count += n
        prev_end = end
        if end == len(ids):
            break
    return math.exp(nll / count)

t0 = time.time()
BASELINE_PPL = perplexity(model, ids)
print(f"GPT-2 small, WikiText-2 test perplexity: {BASELINE_PPL:.2f}   ({time.time() - t0:.0f} s)")
""")

md(r"""
### Getting the matrices out

For head $h$ in layer $\ell$, GPT-2 computes queries $Q$ and keys $K$ (each $n \times 64$) and then

$$S = \frac{QK^\top}{\sqrt{64}} \quad(\text{scores}), \qquad A = \operatorname{softmax}_\text{row}\big(S \text{ with the future masked out}\big) \quad(\text{attention}).$$

We rebuild $S$ from GPT-2's own weights and check that our softmax reproduces GPT-2's attention exactly.
""")

code(r"""
@torch.no_grad()
def scores_and_attention(x):
    # Returns S (scores, full n x n, no mask) and A (attention), both shaped (L, H, n, n), float64 on CPU.
    out = model(x.unsqueeze(0).to(DEVICE), output_attentions=True, output_hidden_states=True)
    S = []
    for l, blk in enumerate(model.transformer.h):
        h = blk.ln_1(out.hidden_states[l])                      # input to layer l
        q, k, _ = blk.attn.c_attn(h).split(model.config.n_embd, dim=2)
        q = q.view(1, -1, H, D_HEAD).transpose(1, 2)
        k = k.view(1, -1, H, D_HEAD).transpose(1, 2)
        S.append((q @ k.transpose(-1, -2) / math.sqrt(D_HEAD))[0])
    S = torch.stack(S).cpu().double()
    A = torch.stack([a[0] for a in out.attentions]).cpu().double()
    return S, A

causal = torch.tril(torch.ones(N_TOK, N_TOK, dtype=torch.bool))
def masked_softmax(S):
    return torch.softmax(S.masked_fill(~causal, float("-inf")), dim=-1)

S0, A0 = scores_and_attention(passages[0])
print("max |our softmax - GPT-2's attention| =", (masked_softmax(S0) - A0).abs().max().item())
""")

md(r"""
## 2. Three facts we can prove before looking at any data

These are exact statements. Checking them on real numbers is a good test that the pipeline is right, and each one is
a course result.

**Fact 1: the scores have rank at most 64 (Ch. 4).** $S = QK^\top/8$ where $Q$ and $K$ are $n\times 64$.
The rank of a product is at most the rank of each factor, so $\operatorname{rank}(S) \le 64$ even though $S$ is
$256 \times 256$.

**Fact 2: causal attention is *exactly* full rank (Ch. 3).** $A$ is lower triangular (no looking ahead) and every
diagonal entry is positive (softmax never outputs 0). The determinant of a triangular matrix is the product of its
diagonal, so $\det A > 0$ and $\operatorname{rank}(A) = n$. *So "attention is low-rank" can never be true exactly;
it can only be true approximately.* That is why the rest of the notebook measures how fast singular values decay.

**Fact 3: its eigenvalues are its diagonal (Ch. 7).** For a triangular matrix, the eigenvalues are the diagonal
entries. Each row of $A$ sums to 1 (a *row-stochastic* matrix). The first token can only look at itself, so
$A_{11} = 1$ always.
""")

code(r"""
# GPT-2 runs in 32-bit floats, so "zero" singular values come out near 1e-8 of the largest one.
# Count only singular values above 1e-5 of the largest (a standard float32 tolerance).
rank_S = torch.linalg.matrix_rank(S0, rtol=1e-5).flatten()
s_A = torch.linalg.svdvals(A0)
diag = torch.diagonal(A0, dim1=-2, dim2=-1)
logdet = torch.log(diag).sum(-1)

# Eigenvalues vs diagonal for one head (layer 5, head 1)
ev = torch.linalg.eigvals(A0[5, 1]).real.sort().values
dg = diag[5, 1].sort().values

pd.DataFrame({
    "Check": ["Fact 1: numerical rank of S, tolerance 1e-5 (all 144 heads)",
              "Fact 2: smallest diagonal entry of A",
              "Fact 2: log det A = sum of log diagonal (most negative head)",
              "Fact 2: smallest singular value of A (any head)",
              "Fact 3: row sums of A (max error)",
              "Fact 3: A[0,0] (all heads)",
              "Fact 3: max |sorted eigenvalues - sorted diagonal| (L5 H1)"],
    "Value": [f"min {rank_S.min().item()}, max {rank_S.max().item()} (of n = {N_TOK})",
              f"{diag.min().item():.2e}  (> 0, so det A > 0)",
              f"{logdet.min().item():.1f}  (finite, so A is invertible)",
              f"{s_A.min().item():.2e}  (invertible, but very badly conditioned)",
              f"{(A0.sum(-1) - 1).abs().max().item():.1e}",
              f"{A0[..., 0, 0].min().item():.6f}",
              f"{(ev - dg).abs().max().item():.1e}"],
}).style.hide(axis="index")
""")

code(r"""
# Picture of Fact 1 vs Fact 2 for one head: S has a cliff at 64, A never hits zero.
l, h = 5, 1
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
lim = S0[l, h].abs().quantile(0.99).item()
ax[0].imshow(S0[l, h], cmap="RdBu_r", vmin=-lim, vmax=lim)
ax[0].set_title(f"Scores S  (layer {l}, head {h})"); ax[0].set_xlabel("key token j"); ax[0].set_ylabel("query token i")
ax[1].imshow(A0[l, h] ** 0.5, cmap="Blues")
ax[1].set_title("Attention A  (√ for visibility)"); ax[1].set_xlabel("key token j")
sS = torch.linalg.svdvals(S0[l, h]); sA = torch.linalg.svdvals(A0[l, h])
ax[2].semilogy(np.arange(1, N_TOK + 1), (sS / sS[0]).clamp_min(1e-18), color=MUTED, lw=2, label="scores S")
ax[2].semilogy(np.arange(1, N_TOK + 1), sA / sA[0], color=ACCENT, lw=2, label="attention A")
ax[2].axvline(D_HEAD, color=WARM, ls="--", lw=1); ax[2].text(D_HEAD + 6, 1e-13, "rank(S) ≤ 64:\nS drops to\nrounding noise", color=WARM, fontsize=9)
ax[2].set(title="Singular values (÷ largest)", xlabel="index i", ylim=(1e-18, 2)); ax[2].legend(frameon=False)
plt.tight_layout(); plt.savefig(FIG / "fact1_fact2_one_head.png", dpi=160, bbox_inches="tight"); plt.show()
""")

md(r"""
## 3. E1: Spectral survey of all 144 heads

**Plain words.** If a matrix is "nearly low-rank", a few of its singular values are big and the rest are tiny.
We measure that two ways for every head, on all 50 passages:

* **k90:** the fewest singular values that hold 90% of the matrix's energy ($\sum \sigma_i^2$). Out of $n = 256$.
* **Effective rank** (Roy & Vetterli, 2007): $\exp(\text{entropy of } \sigma_i/\sum\sigma_j)$. It equals $r$ when
  there are $r$ equal singular values and the rest are 0, so it reads like a "soft" rank.

**Control (random-score baseline).** A causal softmax matrix has some structure no matter what goes in.
To see what GPT-2 *learned*, we also feed each head random Gaussian scores with the same spread as its real scores
and measure the same numbers. Real heads far below the baseline are genuinely low-rank; heads near it are not.
""")

code(r"""
def spectrum_stats(M):
    # M: (..., n, n). Returns singular values, k90 and effective rank.
    s = torch.linalg.svdvals(M)
    e = s ** 2
    cum = e.cumsum(-1) / e.sum(-1, keepdim=True)
    k90 = (cum < ENERGY).sum(-1) + 1
    p = s / s.sum(-1, keepdim=True)
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-300))).sum(-1))
    return s, k90, erank

rows, mean_sv_A, mean_sv_rand = [], torch.zeros(L, H, N_TOK, dtype=torch.float64), torch.zeros(L, H, N_TOK, dtype=torch.float64)
gen = torch.Generator().manual_seed(0)
t0 = time.time()
for p_idx, x in enumerate(passages):
    S, A = scores_and_attention(x)
    sd = torch.stack([S[l, h][causal].std() for l in range(L) for h in range(H)]).view(L, H, 1, 1)
    A_rand = masked_softmax(torch.randn(S.shape, generator=gen, dtype=torch.float64) * sd)

    sv_S, k_S, r_S = spectrum_stats(S)
    sv_A, k_A, r_A = spectrum_stats(A)
    sv_R, k_R, r_R = spectrum_stats(A_rand)
    mean_sv_A += sv_A / sv_A[..., :1] / N_PASSAGES
    mean_sv_rand += sv_R / sv_R[..., :1] / N_PASSAGES
    sink = A[..., 1:, 0].mean(-1)            # average attention every token pays to token 0
    for l in range(L):
        for h in range(H):
            rows.append(dict(passage=p_idx, layer=l, head=h,
                             k90_S=k_S[l, h].item(), erank_S=r_S[l, h].item(),
                             k90_A=k_A[l, h].item(), erank_A=r_A[l, h].item(),
                             k90_rand=k_R[l, h].item(), erank_rand=r_R[l, h].item(),
                             sink=sink[l, h].item()))
stats = pd.DataFrame(rows)
stats.to_csv(RES / "e1_e2_per_passage.csv", index=False)
head = stats.groupby(["layer", "head"]).mean(numeric_only=True).drop(columns="passage")
head.to_csv(RES / "e1_e2_per_head.csv")
print(f"{len(stats):,} (passage, head) pairs in {time.time() - t0:.0f} s")
head[["k90_A", "k90_rand", "erank_A", "erank_rand", "k90_S", "erank_S"]].describe().round(1)
""")

code(r"""
# Headline figure: 12 x 12 heatmap of k90 for attention A
grid = head["k90_A"].unstack("head").values
fig, ax = plt.subplots(figsize=(7.5, 6.2))
im = ax.imshow(grid, cmap="viridis_r", vmin=1, vmax=N_TOK)
for l in range(L):
    for h in range(H):
        v = grid[l, h]
        ax.text(h, l, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                color="black" if v < 0.45 * N_TOK else "white")
ax.set(xticks=range(H), yticks=range(L), xlabel="head", ylabel="layer",
       title=f"k90 of attention: singular values needed for 90% energy (of n = {N_TOK})")
fig.colorbar(im, ax=ax, shrink=0.8, label="k90 (lower = more low-rank)")
plt.tight_layout(); plt.savefig(FIG / "e1_k90_heatmap.png", dpi=160, bbox_inches="tight"); plt.show()
""")

code(r"""
# Singular value decay: every head (coloured by layer) vs. the random-score baseline
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
cmap = plt.get_cmap("plasma")
i = np.arange(1, N_TOK + 1)
for l in range(L):
    for h in range(H):
        ax[0].loglog(i, mean_sv_A[l, h], color=cmap(l / (L - 1)), lw=0.7, alpha=0.6)
ax[0].loglog(i, mean_sv_rand.mean((0, 1)), color="black", lw=2.2, ls="--", label="random-score baseline")
ax[0].set(title="Singular values of A, all 144 heads (÷ largest)", xlabel="index i", ylabel="σᵢ / σ₁", ylim=(1e-4, 1.1))
ax[0].legend(frameon=False, loc="lower left")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, L - 1)); fig.colorbar(sm, ax=ax[0], label="layer")

bins = np.linspace(0, N_TOK, 33)
ax[1].hist(head["k90_rand"], bins=bins, color=MUTED, alpha=0.8, label="random-score baseline")
ax[1].hist(head["k90_A"], bins=bins, color=ACCENT, alpha=0.8, label="GPT-2 heads")
ax[1].set(title="k90 per head (mean over 50 passages)", xlabel="k90", ylabel="number of heads")
ax[1].legend(frameon=False)
plt.tight_layout(); plt.savefig(FIG / "e1_decay_and_k90_hist.png", dpi=160, bbox_inches="tight"); plt.show()
""")

md(r"""
### A likely explanation to test: the "attention sink"

Many GPT-2 heads send most of their attention to the very first token. Then most rows of $A$ look like
$(1, 0, 0, \dots)$: nearly the same row repeated, which is close to rank 1. Below, we plot each head's k90 against
how much attention it pays to token 0.
""")

code(r"""
fig, ax = plt.subplots(figsize=(6.5, 4.3))
sc = ax.scatter(head["sink"], head["k90_A"], c=head.index.get_level_values("layer"), cmap="plasma", s=28)
ax.axhline(head["k90_rand"].mean(), color=MUTED, ls="--", lw=1)
ax.text(0.98, head["k90_rand"].mean() + 4, "random-score baseline", ha="right", color=MUTED, transform=ax.get_yaxis_transform())
ax.set(xlabel="average attention to token 0 (the 'sink')", ylabel="k90 of A", title="Heads that dump attention on token 0 are low-rank")
fig.colorbar(sc, label="layer")
plt.tight_layout(); plt.savefig(FIG / "e1_sink_vs_k90.png", dpi=160, bbox_inches="tight"); plt.show()
print("Spearman correlation (sink, k90):", round(head["sink"].corr(head["k90_A"], method="spearman"), 3))
""")

md(r"""
## 4. E2: Before vs. after softmax

**Plain words.** The scores $S$ have rank at most 64 (Fact 1). Softmax is applied entry by entry, and a nonlinear
function of a low-rank matrix is usually *not* low-rank (Bhojanapalli et al., 2020). The causal mask then makes $A$
exactly full rank (Fact 2). So does the pipeline "scores → softmax" add rank, and by how much?

One small point: dividing each row by its sum (the last step of softmax) is multiplying by an invertible diagonal
matrix, which does not change rank (Ch. 4). So any change in rank comes from the exponential and the mask.
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3))
lay = head.index.get_level_values("layer")
ax[0].scatter(head["erank_S"], head["erank_A"], c=lay, cmap="plasma", s=26)
m = max(head["erank_S"].max(), head["erank_A"].max()) * 1.05
ax[0].plot([0, m], [0, m], color=MUTED, ls="--", lw=1); ax[0].text(m * 0.6, m * 0.63, "no change", color=MUTED, rotation=33)
ax[0].axvline(D_HEAD, color=WARM, ls=":", lw=1); ax[0].text(D_HEAD + 3, 5, "64 = max rank of S", color=WARM, fontsize=9)
ax[0].set(xlabel="effective rank of scores S", ylabel="effective rank of attention A",
          title="Each dot is one head: above the line = softmax added rank")

by_layer = head.groupby("layer")[["erank_S", "erank_A", "erank_rand"]].mean()
w = 0.27; x = np.arange(L)
ax[1].bar(x - w, by_layer["erank_S"], w, color=MUTED, label="scores S")
ax[1].bar(x, by_layer["erank_A"], w, color=ACCENT, label="attention A")
ax[1].bar(x + w, by_layer["erank_rand"], w, color="#c9ced8", label="random-score baseline")
ax[1].set(xticks=x, xlabel="layer", ylabel="effective rank (mean over heads)", title="By layer")
ax[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
plt.tight_layout(); plt.savefig(FIG / "e2_before_after_softmax.png", dpi=160, bbox_inches="tight"); plt.show()

frac_up = (head["erank_A"] > head["erank_S"]).mean()
print(f"Softmax raised effective rank in {frac_up:.0%} of heads; "
      f"median ratio erank(A)/erank(S) = {(head['erank_A'] / head['erank_S']).median():.2f}")
""")

md(r"""
## 5. Summary and next steps

The cell below prints the numbers used in the summary, so the text stays in sync if anything above is re-run
with different settings.
""")

code(r"""
lowest = head["k90_A"].nsmallest(5).round(1)
highest = head["k90_A"].nlargest(5).round(1)
print(f"Baseline perplexity (GPT-2 small, WikiText-2 test): {BASELINE_PPL:.2f}")
print(f"k90 of A, median over heads: {head['k90_A'].median():.0f} of {N_TOK}   "
      f"(random-score baseline: {head['k90_rand'].median():.0f})")
print(f"Heads with k90 below 10% of n: {(head['k90_A'] < 0.1 * N_TOK).sum()} of {L * H}")
print(f"Heads within 10% of the random baseline: {(head['k90_A'] > 0.9 * head['k90_rand']).sum()} of {L * H}")
print("\nMost low-rank heads (layer, head) -> k90:\n", lowest.to_string())
print("\nLeast low-rank heads (layer, head) -> k90:\n", highest.to_string())
""")

md(r"""
### What the first run shows (50 passages × 144 heads, n = 256)

1. **The pipeline is right.** Our rebuilt attention matches GPT-2's to $3\times10^{-7}$, and the baseline perplexity
   (25.17) uses the Hugging Face sliding-window recipe; the GPT-2 paper's 29.41 uses a different protocol, so the two are not directly comparable.
2. **All three facts hold on real data.** Scores drop to rounding noise after singular value 64. Every $A$ is
   invertible (smallest diagonal entry about $10^{-13}$), but its smallest singular value is about $10^{-21}$:
   *exactly* full rank, yet numerically almost singular. That gap is the whole story of this project.
3. **By energy, most heads are extremely low-rank.** The median head needs only **3 of 256** singular values for
   90% of its energy, against **73** for random scores. 101 of 144 heads need fewer than 26.
4. **But that is mostly the "attention sink".** Heads that send much of their attention to token 0 have k90 ≈ 1
   (Spearman correlation −0.76). A matrix whose rows all look like $(1, 0, 0, \dots)$ is nearly rank 1, so k90 is
   measuring *where* attention goes, not how rich the pattern is.
5. **Effective rank tells a milder story.** By effective rank, the median head is about 65 of 256. Layers 0–3 are close
   to the random baseline (layer 0 is above it); from layer 5 on, heads sit at less than half of it.
6. **Softmax adds rank, a lot.** Effective rank rose in 90% of heads, by a median factor of 4.5. The scores $S$ are
   even more concentrated than their 64 limit suggests (median k90 = 2), likely because part of $S$ is constant
   along each row, and softmax ignores a per-row constant.

**Open question these results raise:** does a low-rank $A$ that only captures the sink still predict well?
E4 answers that directly.
""")

md(r"""
**Next experiments (from the proposal)**

* **E3 Length scaling.** Re-run with `N_TOK` = 64, 128, 256, 512, 1,024. Linformer's claim is that k90 stays
  flat as $n$ grows. If it grows with $n$, a fixed-rank projection will eventually break.
* **E4 Low-rank replacement.** Swap each head's $A$ for its best rank-$k$ approximation (Eckart–Young) inside the
  forward pass, and plot perplexity against $k$, relative to the baseline above. This tests whether "low energy"
  also means "unimportant for predictions".
* **E2b Sink removed.** Re-measure with the first column of $A$ dropped (and with the per-row mean of $S$
  removed), to separate the sink from the rest of the pattern.
* **E5 Rank collapse (stretch).** Track the effective rank of the token representations layer by layer
  (Dong et al., 2021), with and without residual connections.

**Files written:** `figures/*.png` (one per experiment) and `results/e1_e2_per_head.csv` (one row per head).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python"}})
nbf.write(nb, "attention_lowrank_starter.ipynb")
print("wrote attention_lowrank_starter.ipynb")
