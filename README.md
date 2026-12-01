# Does Attention Only Look Low-Rank?

A spectral study of all 144 attention heads of GPT-2 small on real Wikipedia text (WikiText-2). We test the assumption behind efficient-attention methods such as Linformer: that a trained transformer's attention matrices are approximately low-rank, with a rank that does not grow with input length.

Group project, AI 211 Computational Linear Algebra for AI, UP Diliman · **Hertz So Good:** Judelle Enriquez-Gaza, John Bernard Villarosa, Rixdon Niño Mape

**Paper:** [`paper/paper.pdf`](paper/paper.pdf) · **Notebook:** [`notebooks/attention_lowrank_full.ipynb`](notebooks/attention_lowrank_full.ipynb)

## Key results

| Result | What it means |
|---|---|
| **3.4 → 40** | Median k₉₀ (singular values needed for 90% of the energy, out of 256), before and after removing the first token. Random-score control: 73. |
| **ρ = −0.76** | Spearman correlation between a head's attention to the first token and its k₉₀ |
| **n^0.96–1.13** | Growth of effective rank with sequence length, 64 to 1,024 tokens. A fixed rank would be n⁰. |
| **2.9×** | Perplexity when every head keeps 90% of its energy. Staying within 5% needs k = 128 of 256. |

![k90 of every head](figures/e1_k90_heatmap.png)

---

## The problem: the quadratic cost of attention rests on an untested assumption

In a transformer, every token computes a weight for every earlier token. For one head these weights form an `n × n` attention matrix `A`, where `n` is the number of tokens. Computing and storing it costs `O(n²)` per head, and GPT-2 small has 144 heads. This quadratic cost is the main limit on how long an input a language model can read.

A widely used remedy assumes `A` is approximately low-rank. Linformer (Wang et al., 2020) projects keys and values down to a fixed dimension `k` and argues that `k` need not grow with `n`. If that holds, each head can be stored as a few vectors instead of a full matrix.

Whether it holds for a trained model on real text depends on how "low-rank" is measured. A matrix can concentrate most of its energy in a few singular values and still need many of them to do its job. The project therefore asks two separate questions:

1. **Does attention look low-rank?** Spectral measures (k₉₀, effective rank) on every head, against a control that separates learned structure from structure every causal softmax matrix has.
2. **Does the model still work when attention is made low-rank?** Replace each head with its best rank-`k` approximation inside the forward pass and measure perplexity.

Related questions follow from the same matrices: what drives the low rank (we find the *attention sink*), how rank scales with `n`, and why stacking attention layers without the rest of the network collapses every token to one vector (Dong et al., 2021).

## Data: released GPT-2 weights on real Wikipedia text

| Item | Details |
|---|---|
| Model | GPT-2 small (Radford et al., 2019), released weights via Hugging Face Transformers: 124M parameters, 12 layers × 12 heads, head size d = 64 |
| Corpus | WikiText-2 raw, test split (Merity et al., 2017): verified Good and Featured Wikipedia articles, 287,644 GPT-2 tokens. Included in [`data/`](data/). |
| Baseline | Perplexity 25.17 (sliding window, 1,024 context, stride 512, Hugging Face protocol). The GPT-2 paper reports 29.41 under a different protocol, so the two are not directly comparable. |
| Samples | E1, E2: 50 non-overlapping 256-token passages spread through the test split. E3: 20 passages at each n = 64 to 1,024. E4: 64 windows of 256 tokens (16,384 tokens). E5: 20 passages. |
| Matrices | Q and K recomputed from each layer's input with GPT-2's own weights; our causal softmax matches the model's attention to 3 × 10⁻⁷. 7,200 attention matrices per spectral survey. |
| Control | For every head and passage, Gaussian scores with the same standard deviation as the real scores, passed through the same causal softmax. A head counts as low-rank because of learning only if it sits well below this control. |

No synthetic data is used for any result. Everything runs on a laptop CPU (Apple M1 Pro) in about one hour; cached results reproduce the figures in a few minutes.

## Linear algebra: three exact facts, the SVD from AᵀA, and Markov chains

For one head with queries `Q` and keys `K` (both `n × 64`), GPT-2 forms

```
S = QKᵀ / √d          A = softmax_row(S + M)
```

where the causal mask `M` is −∞ above the diagonal and 0 elsewhere. The head outputs `AV`: each output row is a weighted average of value vectors.

### Three exact facts, each from a course result

> **Proposition 1 (score rank).** rank(S) ≤ 64. Every column of QKᵀ is Q times a vector, so it lies in the column space of Q, whose dimension is at most d (Larson §4.6).

> **Proposition 2 (causal attention is invertible).** A is lower triangular with a strictly positive diagonal (the mask zeroes the upper triangle; softmax outputs are positive elsewhere). Its determinant is the product of the diagonal (Larson §3.1), so det A > 0 and rank(A) = n exactly.

> **Proposition 3 (eigenvalues).** The eigenvalues of A are its diagonal entries A₁₁, …, Aₙₙ (Larson §7.1), and A₁₁ = 1 because the first token can attend only to itself.

Proposition 2 means "attention is low-rank" can never be literally true for a causal model. It can only mean the singular values decay quickly, and the project measures that decay.

### Singular values from orthogonal diagonalization

The SVD is not in the course handouts, so we build it from Larson §7.3. AᵀA is symmetric, so AᵀA = VΛVᵀ with orthogonal V and eigenvalues λᵢ ≥ 0 (since xᵀAᵀAx = ‖Ax‖² ≥ 0). The singular values are σᵢ = √λᵢ, and

```
A = Σ σᵢ uᵢ vᵢᵀ ,   uᵢ = A vᵢ / σᵢ
‖A − A_k‖²_F = Σ_{i>k} σᵢ²     (Eckart–Young: A_k is the best rank-k matrix)
```

Two measures of approximate rank: **k₉₀**, the smallest k holding 90% of Σσᵢ², which is dominated by the top singular values; and **effective rank** (Roy & Vetterli, 2007), exp(−Σ pᵢ log pᵢ) with pᵢ = σᵢ/Σσⱼ, which uses the whole spectrum.

### Attention as a Markov chain

Each row of A sums to 1, so A is a (row-)stochastic matrix (Larson §2.5, transposed convention). A product of attention matrices across layers is a multi-step Markov chain, and by Proposition 3 token 1 is an **absorbing state**. Repeated multiplication acts like the power method (Larson §10.3): every direction except the dominant one dies out, which predicts rank collapse.

| Course result | Larson | Where it is used |
|---|---|---|
| Rank, column space | §4.6 | Proposition 1; why softmax raises rank (E2) |
| Determinant of a triangular matrix | §3.1 | Proposition 2; re-masking restores full rank (E4) |
| Eigenvalues of a triangular matrix | §7.1 | Proposition 3; the absorbing first token |
| Orthogonal diagonalization of AᵀA | §7.3 | SVD, k₉₀, effective rank, rank-k truncation (E1–E4) |
| Stochastic matrices, absorbing chains | §2.5 | Attention sink, rank collapse (E2, E5) |
| Power method | §10.3 | Collapse rate with and without the residual (E5) |
| Floating point, ill-conditioning | §10.1 | Numerical rank of S; σ_min(A) ≈ 10⁻²¹ despite full rank |

## Initial results: attention looks low-rank, but does not behave low-rank

All experiments below are complete and reproducible from [`notebooks/attention_lowrank_full.ipynb`](notebooks/attention_lowrank_full.ipynb).

### The three facts hold on the real model

| Check (passage 1, all 144 heads, n = 256) | Value |
|---|---:|
| Numerical rank of S (tolerance 10⁻⁵σ₁) | 64 in every head |
| Smallest diagonal entry of A | 1.6 × 10⁻¹³ |
| Smallest singular value of A | 1.8 × 10⁻²¹ |
| A₁₁ | 1 in every head |
| Max \|eigenvalue − diagonal entry\| | 0 |

Every attention matrix is exactly invertible, yet its smallest singular value is about 10⁻²¹: full rank in exact arithmetic, nearly singular in floating point.

![Facts 1 and 2 on one head](figures/fact1_fact2_one_head.png)

### E1 and E2: the low energy rank is mostly the attention sink

By energy, attention looks extremely low-rank: the median head needs k₉₀ = 3.4 of 256 singular values against 73 for the random control, and in layers 5–11 the median is 1.2.

The cause is the **attention sink** (Xiao et al., 2024): many heads send most of their weight to the first token. A matrix whose rows are close to (1, 0, …, 0) is close to rank 1, so k₉₀ mostly measures *where* attention goes. Removing token 1 raises the median k₉₀ from 3.4 to 40 and the effective rank from 65 to 113 (Spearman ρ = −0.76 between sink strength and k₉₀, p < 10⁻²⁷).

Softmax itself raises rank: effective rank is higher for A than for S in 90% of heads, by a median factor of 4.5. Row normalization cannot do this (it is an invertible diagonal scaling); the entrywise exponential and the triangular mask do.

![Sink vs k90](figures/e2b_sink_vs_k90.png)
![E2 and E2b](figures/e2_e2b_softmax_and_sink.png)

### E3: rank grows in proportion to sequence length

Fitting `measure ∝ n^b` from n = 64 to 1,024 gives b = 0.96 to 1.13 for effective rank in every layer group, with or without token 1. The fixed-rank assumption is b = 0.

The only flat curve is late-layer k₉₀ of A itself, which stays at 1 because of the sink; without token 1 it grows with b = 0.91. At n = 1,024 the median late-layer head without token 1 has effective rank 390.

![E3 length scaling](figures/e3_length_scaling.png)

### E4: low energy is not low importance

Perplexity relative to the unmodified model (44.18 on these windows) with every head replaced by its rank-k approximation, re-masked.

- **90% energy is far from enough.** Keeping 90% of each head's energy (26 singular values on average) raises perplexity 2.9-fold; 99% costs 8% and 99.9% costs 0.7%. A fixed rank needs k = 128 of 256 to stay within 5%.
- **Errors compound with depth.** Rank 8 in any single layer costs 1.1% to 5.9%. The twelve single-layer costs sum to 32%, yet rank 8 in all layers at once costs 416%.
- **Future leakage.** A_k is a sum of outer products and puts weight on future tokens, so each approximation is re-masked; an invalid control that skips this step is reported for comparison. Re-masking restores full rank, as Proposition 2 predicts.

![E4 low-rank replacement](figures/e4_low_rank_replacement.png)

### E5: attention alone collapses; the full model does not

Iterating X ← ĀX with the real head-averaged attention matrices falls from 0.78 to 1.2 × 10⁻⁴ after 12 layers and to the numerical floor by layer 24, as the absorbing-chain and power-method view predicts.

With a residual, X ← ½(I + Ā)X, the eigenvalues ½(1 + Āᵢᵢ) move toward 1, the gap to the dominant eigenvalue shrinks, and collapse slows (2.1 × 10⁻² after 12 layers). The real model stays far from collapse, so the MLPs and layer normalization actively keep tokens apart.

![E5 rank collapse](figures/e5_rank_collapse.png)

## Remaining work before submission

| Task | Purpose | Owner |
|---|---|---|
| Repeat E1 and E4 on GPT-2 medium (24 layers) | Check whether the sink effect and depth compounding hold at larger scale | Experiments lead |
| Renormalize rows after re-masking in E4 | Keep the truncated matrix stochastic; isolate the effect of row sums | Experiments lead |
| Bound the E5 collapse rate by the second eigenvalue | Compare predicted and measured rates with and without the residual | Math lead |
| Paper revision, figures, presentation | Final report and slides; group review of every claim | Documentation lead |

Limitations stated in the paper: one model and one corpus; truncation after training without fine-tuning; 256-token windows in E4 for CPU cost; E5 uses head-averaged attention and a simplified residual.

---

## Repository layout

```
Attention_Lowrank/
├── README.md                      this overview
├── requirements.txt               Python packages
├── data/wikitext-2-raw-v1/        WikiText-2 raw: train, validation, test (parquet)
├── src/lowrank_lib.py             shared code: loading, S and A extraction, spectra, attention hook for E4
├── notebooks/
│   ├── attention_lowrank_full.ipynb   main notebook: facts, E1–E5, results, conclusions (executed)
│   └── archive/                       first version (facts, E1, E2 only), kept for reference
├── scripts/
│   ├── build_full_notebook.py     generates the main notebook (edit this, then rebuild)
│   ├── export_tutorial_data.py    exports the data used by the tutorial page
│   └── archive/                   generator for the archived first notebook
├── results/                       cached experiment results (CSV/NPZ); delete to recompute
├── figures/                       one figure per experiment (starter/ = first version)
├── paper/                         paper.tex, paper.pdf and its figures (IEEE conference format)
└── docs/
    ├── proposal/index.html        the proposal overview page
    └── tutorial/index.html        interactive tutorial and study guide (needs tutorial_data.json beside it)
```

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate     # or: uv venv --python 3.12 .venv
pip install -r requirements.txt
python scripts/build_full_notebook.py                 # only needed after editing the builder
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/attention_lowrank_full.ipynb
```

The notebook loads cached results from `results/`, so a re-run takes a few minutes. Delete `results/` (or set `RECOMPUTE = True` in the notebook) to recompute everything, which takes about one hour on a laptop CPU. GPT-2 weights download automatically from Hugging Face; WikiText-2 is read from `data/`.

To view the tutorial locally, serve the folder (the page loads its data file over HTTP): `python -m http.server -d docs/tutorial` and open http://localhost:8000.

To rebuild the paper: `cd paper && tectonic paper.tex` (or upload the `paper/` folder to Overleaf).

## References

1. S. Wang, B. Z. Li, M. Khabsa, H. Fang, H. Ma. "Linformer: Self-attention with linear complexity." arXiv:2006.04768, 2020. [arxiv.org/abs/2006.04768](https://arxiv.org/abs/2006.04768)
2. S. Bhojanapalli, C. Yun, A. S. Rawat, S. J. Reddi, S. Kumar. "Low-rank bottleneck in multi-head attention models." ICML 2020. [arxiv.org/abs/2002.07028](https://arxiv.org/abs/2002.07028)
3. Y. Dong, J.-B. Cordonnier, A. Loukas. "Attention is not all you need: Pure attention loses rank doubly exponentially with depth." ICML 2021. [arxiv.org/abs/2103.03404](https://arxiv.org/abs/2103.03404)
4. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. "Efficient streaming language models with attention sinks." ICLR 2024. [arxiv.org/abs/2309.17453](https://arxiv.org/abs/2309.17453)
5. C. Eckart, G. Young. "The approximation of one matrix by another of lower rank." Psychometrika 1(3), 1936.
6. O. Roy, M. Vetterli. "The effective rank: A measure of effective dimensionality." EUSIPCO 2007.
7. A. Radford et al. "Language models are unsupervised multitask learners." OpenAI, 2019.
8. S. Merity, C. Xiong, J. Bradbury, R. Socher. "Pointer sentinel mixture models." ICLR 2017. [arxiv.org/abs/1609.07843](https://arxiv.org/abs/1609.07843)
9. R. Larson. *Elementary Linear Algebra*, 8th ed. Cengage, 2017.
