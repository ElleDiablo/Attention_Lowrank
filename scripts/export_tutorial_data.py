"""Exports the real GPT-2 data used by the tutorial page (docs/tutorial/tutorial_data.json). Run from the repo root."""
import json, sys, numpy as np, pandas as pd, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import lowrank_lib as lr
tok, model, ids = lr.load("cpu")
text = "Robert Boulter is an English film, television and theatre actor. He had a guest starring role on the television series The Bill in 2000."
x = tok(text, return_tensors="pt").input_ids[0][:32]
toks = [tok.decode([t]) for t in x]
S, A, hidden = lr.scores_and_attention(model, x)
n = len(x)
_, k90, er = lr.spectrum_stats(A)
sink = A[..., 1:, 0].mean(-1)
prev = torch.stack([A[..., i, i - 1] for i in range(1, n)], -1).mean(-1)
cands = [(l, h) for l in range(12) for h in range(12)]
sink_head = max(cands, key=lambda c: sink[c].item())
prev_head = max(cands, key=lambda c: prev[c].item())
rich_head = max(cands, key=lambda c: er[c].item())
print("sink", sink_head, sink[sink_head].item(), "prev", prev_head, prev[prev_head].item(), "rich", rich_head, er[rich_head].item())
heads = {}
for name, (l, h) in [("sink", sink_head), ("previous", prev_head), ("rich", rich_head)]:
    M = A[l, h]
    U, s, Vt = torch.linalg.svd(M)
    r = lambda t: np.round(t.numpy(), 5).tolist()
    heads[name] = dict(layer=l, head=h, A=r(M), U=r(U), s=r(s), Vt=r(Vt), k90=int(k90[l, h]), erank=round(er[l, h].item(), 1),
                       sink=round(sink[l, h].item(), 3))
# E5 gossip: head-averaged attention per layer, and the first principal component of the token embeddings as a 1-D "colour"
Abar = A.mean(1)
X0 = hidden[0] - hidden[0].mean(0)
pc1 = torch.linalg.svd(X0, full_matrices=False)[0][:, 0] * torch.linalg.svdvals(X0)[0]
pc1 = (pc1 - pc1.min()) / (pc1.max() - pc1.min())
res = ROOT / "results"
h = pd.read_csv(f"{res}/e1_full_per_head.csv")
e3 = pd.read_csv(f"{res}/e3_length_scaling.csv"); e3["g"] = np.where(e3.layer <= 4, "early", "late")
e4 = pd.read_csv(f"{res}/e4_low_rank_replacement.csv"); base = e4.loc[e4.variant == "baseline", "ppl"].item()
e5 = pd.read_csv(f"{res}/e5_rank_collapse.csv")
out = dict(
    tokens=toks, heads=heads,
    gossip=dict(Abar=np.round(Abar.numpy(), 5).tolist(), start=np.round(pc1.numpy(), 4).tolist()),
    e1=dict(k90=h.pivot(index="layer", columns="head", values="k90_A").round(1).values.tolist(),
            erank_layer=h.groupby("layer")[["erank_A", "erank_nosink", "erank_rand"]].mean().round(1).to_dict("list")),
    e3={g: e3[e3.g == g].groupby("n")[["erank_A", "erank_nosink", "erank_rand"]].median().round(1).reset_index().to_dict("list")
        for g in ["early", "late"]},
    e4=dict(base=round(base, 2),
            rank=e4[e4.variant == "rank k"].sort_values("k")[["k", "ppl"]].round(2).to_dict("list"),
            energy=e4[e4.variant.str.startswith("energy")][["variant", "mean_k", "ppl"]].round(2).to_dict("list"),
            layer=e4[e4.variant == "rank 8, one layer"].sort_values("layer")["ppl"].round(2).tolist()),
    e5=e5.groupby(["path", "depth"])["dist"].median().unstack("path").reset_index().replace({np.nan: None}).to_dict("list"),
)
json.dump(out, open(ROOT / "docs" / "tutorial" / "tutorial_data.json", "w"), separators=(",", ":"))
print("tokens", toks)
print("wrote docs/tutorial/tutorial_data.json")
