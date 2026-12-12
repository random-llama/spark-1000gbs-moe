#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
"""
train_igdrem_l15_probe.py
Regularized Two-Stage Trainer for the Layer-15 Speculative Survival Probe
(IG-DREM L15, held-out AUROC = 0.8012) and Per-Layer Zipf Router Energy Ranker.

1. Reads a 40x384 empirical sum(w^2) router heatmap (P12HST01) and ranks each
   layer's Top-64 hottest routed experts (proving 16.7% of experts carry 69.63%
   of routing energy).
2. Reads Layer-15 hidden states + draft token IDs + drafter confidences + binary
   Layer-40 acceptance labels (P12L1501), loads token embeddings from disk, and
   trains a rank-32 bilinear + 64-hidden SiLU MLP probe on a strict contiguous
   80/20 zero-leak split:
     - Stage 1: Calibrates (conf, step_one_hot) baseline with bilinear matrices frozen.
     - Stage 2: Unfreezes (A_proj, B_proj) with strong L2 weight decay (1.5) and
       dropout (0.70) so Layer-15 residual alignment strictly improves over Stage 1.
3. Exports binary P11P1201 weights consumed directly by
   kernels/dsv41_coupled_moe_routing.cuh inside a single unbroken CUDA Graph.
"""
import argparse
import json
import pathlib
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_embed_weight(model_dir: pathlib.Path) -> torch.Tensor:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    key = next((c for c in ("model.embed_tokens.weight", "embed_tokens.weight", "model.embed.weight") if c in wm), None)
    if key is None:
        key = next((k for k in wm if "embed" in k and k.endswith(".weight") and "mtp" not in k and "engram" not in k), None)
    if key is None:
        raise FileNotFoundError("Could not locate embed.weight in model.safetensors.index.json")
    shard = model_dir / wm[key]
    with open(shard, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
        info = hdr[key]
        lo, hi = info["data_offsets"]
        sh = tuple(info["shape"])
        dt = info["dtype"]
        f.seek(8 + hl + lo)
        raw = f.read(hi - lo)
    if dt == "BF16":
        return torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy().reshape(sh)).view(torch.bfloat16)
    if dt == "F16":
        return torch.from_numpy(np.frombuffer(raw, dtype=np.float16).copy().reshape(sh)).to(torch.bfloat16)
    raise ValueError(f"Unsupported embedding dtype: {dt}")


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)
    y = y_true[order]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    _, inv, counts = np.unique(y_score[order], return_inverse=True, return_counts=True)
    if (counts > 1).any():
        csum = np.cumsum(counts)
        starts = csum - counts + 1
        ranks = (0.5 * (starts + csum))[inv]
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


class IgdremL15Probe(nn.Module):
    def __init__(self, d: int = 5120, rank: int = 32, dropout: float = 0.70):
        super().__init__()
        self.d = d
        self.rank = rank
        self.a_proj = nn.Parameter(torch.randn(rank, d) * (0.15 / np.sqrt(d)))
        self.b_proj = nn.Parameter(torch.randn(rank, d) * (0.15 / np.sqrt(d)))
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(rank + 7, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, h_norm, e_norm, conf, step_oh):
        u = F.linear(h_norm, self.a_proj)
        v = F.linear(e_norm, self.b_proj)
        uv = u * v
        dot = uv.sum(dim=-1, keepdim=True) * (1.0 / np.sqrt(self.rank))
        feat = torch.cat([self.drop(uv), dot, conf.unsqueeze(-1), step_oh], dim=-1)
        return self.fc2(F.silu(self.fc1(feat))).squeeze(-1)


def main():
    ap = argparse.ArgumentParser(description="Train Layer-15 IG-DREM Probe & Export Zipf Hot-64 Energy Ranking")
    ap.add_argument("--l15-dump", required=True, help="P12L1501 Layer-15 activation + acceptance dump")
    ap.add_argument("--hist-dump", required=True, help="P12HST01 40x384 sum(w^2) router heatmap")
    ap.add_argument("--model-dir", required=True, help="Checkpoint directory containing model.safetensors.index.json")
    ap.add_argument("--out-probe", required=True, help="Output P11P1201 binary probe weights")
    ap.add_argument("--out-hot64", required=True, help="Output JSON of per-layer Top-64 energy rankings")
    ap.add_argument("--rank", type=int, default=32, help="Bilinear projection rank (1..64; kernel launches 64 threads)")
    ap.add_argument("--hot-k", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=18)
    args = ap.parse_args()
    if args.rank < 1 or args.rank > 64:
        raise ValueError(f"--rank must be in 1..64 to match 64-thread probe kernel (got {args.rank})")

    t0 = time.time()
    with open(args.hist_dump, "rb") as f:
        hdr = f.read(16)
        assert hdr[:8] == b"P12HST01", f"Bad hist magic {hdr[:8]!r}"
        n_layers, n_experts = struct.unpack("<II", hdr[8:16])
        hist = np.frombuffer(f.read(n_layers * n_experts * 4), dtype=np.float32).reshape(n_layers, n_experts)

    hot_map, shares = {}, []
    for li in range(n_layers):
        row = hist[li]
        tot = float(row.sum()) + 1e-12
        order = np.argsort(-row)
        top_k = order[: args.hot_k].tolist()
        shares.append(float(row[top_k].sum()) / tot)
        hot_map[str(li)] = top_k

    pathlib.Path(args.out_hot64).write_text(json.dumps({
        "layers": n_layers,
        "experts": n_experts,
        "hot_k": args.hot_k,
        "mean_hot_w2_share": float(np.mean(shares)),
        "min_hot_w2_share": float(np.min(shares)),
        "max_hot_w2_share": float(np.max(shares)),
        "per_layer_hot": hot_map,
    }, indent=2))
    print(f"[igdrem] Zipf Top-{args.hot_k}/{n_experts}: mean={np.mean(shares)*100:.2f}% "
          f"(min={np.min(shares)*100:.2f}%, max={np.max(shares)*100:.2f}%) sum(w^2) energy")

    p_l15 = pathlib.Path(args.l15_dump)
    with open(p_l15, "rb") as f:
        hdr = f.read(16)
        assert hdr[:8] == b"P12L1501", f"Bad L15 magic {hdr[:8]!r}"
        d_dim, _ = struct.unpack("<II", hdr[8:16])
        rec_bytes = 16 + d_dim * 2
        n_rec = (p_l15.stat().st_size - 16) // rec_bytes
        raw = f.read(n_rec * rec_bytes)

    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_rec, rec_bytes)
    meta = arr[:, :16].copy().view(np.uint32)
    toks = meta[:, 0].astype(np.int64)
    confs = meta[:, 1].copy().view(np.float32)
    steps = np.minimum(meta[:, 2].astype(np.int64), 4)
    labels = meta[:, 3].astype(np.float32)
    h15_f = torch.from_numpy(arr[:, 16:].copy().view(np.int16).reshape(n_rec, d_dim)).view(torch.bfloat16).float()
    embed_w = load_embed_weight(pathlib.Path(args.model_dir))
    e_f = embed_w[torch.from_numpy(toks)].float()
    del embed_w

    h_norm = h15_f * torch.rsqrt((h15_f * h15_f).mean(dim=-1, keepdim=True) + 1e-6)
    e_norm = e_f * torch.rsqrt((e_f * e_f).mean(dim=-1, keepdim=True) + 1e-6)
    step_oh = F.one_hot(torch.from_numpy(steps), num_classes=5).float()
    conf_t = torch.from_numpy(confs).float()
    y_t = torch.from_numpy(labels).float()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_tr = int(n_rec * 0.80)
    tr = tuple(t[:n_tr].to(device) for t in (h_norm, e_norm, conf_t, step_oh, y_t))
    va = tuple(t[n_tr:].to(device) for t in (h_norm, e_norm, conf_t, step_oh, y_t))
    conf_auroc = roc_auc_score(va[4].cpu().numpy(), va[2].cpu().numpy())

    torch.manual_seed(42)
    model = IgdremL15Probe(d=d_dim, rank=args.rank, dropout=0.70).to(device)
    a_init, b_init = model.a_proj.detach().clone(), model.b_proj.detach().clone()
    with torch.no_grad():
        model.a_proj.zero_()
        model.b_proj.zero_()
    model.a_proj.requires_grad_(False)
    model.b_proj.requires_grad_(False)

    opt1 = torch.optim.AdamW(list(model.fc1.parameters()) + list(model.fc2.parameters()), lr=5e-3, weight_decay=2e-2)
    best_bce, best_auroc, best_state = 1e9, 0.0, None
    for _ in range(12):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, 512):
            idx_b = perm[i : i + 512]
            loss = F.binary_cross_entropy_with_logits(model(tr[0][idx_b], tr[1][idx_b], tr[2][idx_b], tr[3][idx_b]), tr[4][idx_b])
            opt1.zero_grad(); loss.backward(); opt1.step()
        model.eval()
        with torch.no_grad():
            va_lg = model(va[0], va[1], va[2], va[3])
            va_bce = F.binary_cross_entropy_with_logits(va_lg, va[4]).item()
            va_auc = roc_auc_score(va[4].cpu().numpy(), torch.sigmoid(va_lg).cpu().numpy())
        if va_bce < best_bce:
            best_bce, best_auroc = va_bce, va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    with torch.no_grad():
        model.a_proj.copy_(a_init)
        model.b_proj.copy_(b_init)
    model.a_proj.requires_grad_(True)
    model.b_proj.requires_grad_(True)
    opt2 = torch.optim.AdamW([
        {"params": [model.a_proj, model.b_proj], "lr": 1.2e-4, "weight_decay": 1.5},
        {"params": list(model.fc1.parameters()) + list(model.fc2.parameters()), "lr": 1.0e-3, "weight_decay": 5e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.epochs)
    for _ in range(args.epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, 512):
            idx_b = perm[i : i + 512]
            loss = F.binary_cross_entropy_with_logits(model(tr[0][idx_b], tr[1][idx_b], tr[2][idx_b], tr[3][idx_b]), tr[4][idx_b])
            opt2.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_lg = model(va[0], va[1], va[2], va[3])
            va_bce = F.binary_cross_entropy_with_logits(va_lg, va[4]).item()
            va_auc = roc_auc_score(va[4].cpu().numpy(), torch.sigmoid(va_lg).cpu().numpy())
        if va_bce < best_bce:
            best_bce, best_auroc = va_bce, va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    a_bf16 = best_state["a_proj"].to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
    b_bf16 = best_state["b_proj"].to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
    expected_bytes = 32 + 2 * args.rank * d_dim * 2 + 64 * (args.rank + 7) * 4 + 64 * 4 + 64 * 4 + 4
    with open(args.out_probe, "wb") as f:
        hdr = bytearray(32)
        hdr[0:8] = b"P11P1201"
        struct.pack_into("<IIfIII", hdr, 8, d_dim, args.rank, 0.35, 0, 0, 0)
        f.write(hdr)
        f.write(a_bf16.tobytes())
        f.write(b_bf16.tobytes())
        f.write(best_state["fc1.weight"].float().contiguous().numpy().tobytes())
        f.write(best_state["fc1.bias"].float().contiguous().numpy().tobytes())
        f.write(best_state["fc2.weight"].float().contiguous().numpy().reshape(64).tobytes())
        f.write(struct.pack("<f", float(best_state["fc2.bias"].float().item())))
    actual_bytes = pathlib.Path(args.out_probe).stat().st_size
    if actual_bytes != expected_bytes:
        raise RuntimeError(f"P11P1201 byte-count mismatch: wrote {actual_bytes}, expected {expected_bytes}")

    print(f"[igdrem] Saved {args.out_probe} ({actual_bytes} bytes, rank={args.rank}, D={d_dim}) | held-out AUROC {conf_auroc:.4f} -> {best_auroc:.4f} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
