#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
"""
build_fp8_prefill_shadow.py
Roofline-Split Dual-Format Prefill Shadow Builder (P13FP801 format).

Pre-dequantizes all 40 Attention projection groups (320 matrices/rank:
wq_a, wq_b, wkv, wo_a.slice.{0..3}, wo_b) from an EXL3 RankCache shard,
bakes BOTH input (suh, H_128) and output (H_128, svh) Hadamard rotations
into W_eff [N, K], and quantizes per-row to native Blackwell E4M3 FP8 + FP32
row scales (~2.72 GB/rank, Layer-0 mean cosine similarity = 0.99965).

Strictly dispatched at runtime ONLY during compute-bound Prefill (M >= 128),
while memory-bound Decode (M <= 64) retains 3.0-bpw EXL3 Attention to avoid
doubling LPDDR5x decode traffic.
"""
import argparse
import json
import math
import os
import pathlib
import re
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

ATTN_TR_RE = re.compile(r"^layers\.(\d+)\.attn\.(wq_a|wq_b|wkv|wo_a\.slice\.\d+|wo_b)\|([^|]+\|[^|]+)\|tr$")


def make_had128(device: torch.device) -> torch.Tensor:
    H = torch.tensor([[1.0]], device=device)
    for _ in range(7):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(128.0)).to(torch.float32)


def fwht128_rows(x: torch.Tensor, H128: torch.Tensor) -> torch.Tensor:
    orig = x.shape
    return (x.view(-1, 128) @ H128).view(orig)


def read_rk_index(path: pathlib.Path):
    with open(path, "rb") as f:
        sz = os.path.getsize(path)
        f.seek(sz - 16)
        idx_off, magic = struct.unpack("<Q8s", f.read(16))
        if magic != b"TFDSRK01":
            raise ValueError(f"Bad RankCache magic: {magic!r}")
        f.seek(idx_off)
        return json.loads(f.read(sz - 16 - idx_off).decode("utf-8"))


def main():
    ap = argparse.ArgumentParser(description="Build 320/320 Dual-Rank E4M3 FP8 Prefill Attention Shadow")
    ap.add_argument("--rank", type=int, required=True, choices=[0, 1])
    ap.add_argument("--in-cache", required=True, help="Source TFDSRK01 RankCache file")
    ap.add_argument("--out-file", required=True, help="Output P13FP801 binary path")
    args = ap.parse_args()

    import exllamav3_ext as ext

    t0 = time.time()
    device = torch.device("cuda:0")
    H128 = make_had128(device)
    in_path = pathlib.Path(args.in_cache)
    out_path = pathlib.Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    idx = read_rk_index(in_path)
    ix_map = {row[0]: row for row in idx}
    attn_keys = [row for row in idx if ATTN_TR_RE.match(row[0])]
    print(f"[fp8-shadow r{args.rank}] Processing {len(attn_keys)} Attention matrices from {in_path.name}...", flush=True)

    fp8_meta = []
    fp8_off = 0
    l0_cos = []

    with open(in_path, "rb") as fin, open(out_path, "wb", buffering=16 * 1024 * 1024) as ffp8:
        for i_a, (key, dt, sh, off, nb) in enumerate(attn_keys):
            base_k = key[:-3]
            _, _, _, off_su, nb_su = ix_map[base_k + "|suh"]
            _, _, _, off_sv, nb_sv = ix_map[base_k + "|svh"]
            fin.seek(off)
            raw_tr = np.frombuffer(fin.read(nb), dtype=np.int16).reshape(sh).copy()
            fin.seek(off_su)
            suh = torch.from_numpy(np.frombuffer(fin.read(nb_su), dtype=np.float16).copy()).to(device).float()
            fin.seek(off_sv)
            svh = torch.from_numpy(np.frombuffer(fin.read(nb_sv), dtype=np.float16).copy()).to(device).float()

            kt, nt, w16 = sh
            src_k = w16 // 16
            K, N = kt * 16, nt * 16
            rec = torch.empty((K, N), dtype=torch.float16, device=device)
            ext.reconstruct(rec, torch.from_numpy(raw_tr).to(device), src_k, False, True)
            d_wrot = rec.float()

            # Bake exact Hadamard transforms: y = ((x * suh) @ H_K) @ W_rot @ H_N * svh
            w_t = fwht128_rows(d_wrot, H128) * svh.unsqueeze(0)
            w_eff = fwht128_rows(w_t.T.contiguous(), H128) * suh.unsqueeze(0)  # [N, K]

            row_max = w_eff.abs().amax(dim=1).clamp_min(1e-8)
            w_scale = (row_max / 448.0).contiguous()
            w_fp8 = (w_eff / w_scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()

            if i_a < 8:
                torch.manual_seed(i_a + 10)
                xt = torch.randn((32, K), device=device, dtype=torch.bfloat16).float()
                y_ref = fwht128_rows(fwht128_rows(xt * suh, H128) @ d_wrot, H128) * svh
                y_fp8 = xt @ (w_fp8.float() * w_scale.unsqueeze(1)).T
                l0_cos.append(F.cosine_similarity(y_ref.flatten(), y_fp8.flatten(), dim=0).item())

            b_fp8 = w_fp8.view(torch.uint8).cpu().numpy().tobytes()
            b_sc = w_scale.cpu().numpy().tobytes()
            ffp8.write(b_fp8)
            ffp8.write(b_sc)

            m_a = ATTN_TR_RE.match(key)
            fp8_meta.append({
                "layer": int(m_a.group(1)),
                "name": m_a.group(2),
                "key": base_k,
                "K": K,
                "N": N,
                "off_w": fp8_off,
                "bytes_w": len(b_fp8),
                "off_s": fp8_off + len(b_fp8),
                "bytes_s": len(b_sc),
            })
            fp8_off += len(b_fp8) + len(b_sc)

        meta_b = json.dumps(fp8_meta, separators=(",", ":")).encode("utf-8")
        ffp8.write(meta_b)
        ffp8.write(struct.pack("<Q8s", fp8_off, b"P13FP801"))

    print(f"[fp8-shadow r{args.rank}] Saved {out_path} ({fp8_off/1e9:.3f} GB, {len(fp8_meta)} mats) | "
          f"L0 cos_sim mean={np.mean(l0_cos):.6f} min={np.min(l0_cos):.6f} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
