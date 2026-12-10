#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
"""
calibrate_head_k4_margin.py
Transcodes full-vocabulary 129,280-row lm_head from 6.0 bpw -> 4.0 bpw (HeadK4)
in the Hadamard-rotated domain and measures exact empirical logit perturbation
(RMSE, Delta_max, top-1 agreement, max_mism_margin, and fallback coverage) to
evaluate the Margin-Exact Dual-Precision Target Head break-even inequality:

    p_fallback < 1 - T_fast / T_exact   (33.3% for 4-bit vs 6-bit lm_head)
    z_fast^(1) - z_fast^(2) > 2 * Delta_max  =>  argmax(z_fast) == argmax(z_exact)
"""
import argparse
import json
import os
import struct
import time

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description="Build HeadK4 (4.0-bpw lm_head) and calibrate logit perturbation margin")
    ap.add_argument("--rank", type=int, required=True, choices=[0, 1])
    ap.add_argument("--in-cache", required=True, help="Source TFDSRK01 shard containing 6.0-bpw head|...|tr")
    ap.add_argument("--out-file", required=True, help="Output head_k4_rank{r}.bin path (TFDSRK01 overlay)")
    ap.add_argument("--cal-dump", default="", help="Optional hidden-state calibration dump for Delta_max analysis")
    ap.add_argument("--out-json", default="", help="Optional JSON receipt output path")
    ap.add_argument("--n-states", type=int, default=1000, help="Number of hidden states for logit calibration")
    args = ap.parse_args()

    from exllamav3.modules.quant.exl3_lib.quantize import pack_trellis, quantize_tiles, tensor_core_perm
    import exllamav3_ext as ext

    device = torch.device("cuda:0")
    t0 = time.time()

    with open(args.in_cache, "rb") as f:
        sz = os.path.getsize(args.in_cache)
        f.seek(sz - 16)
        idx_off, magic = struct.unpack("<Q8s", f.read(16))
        assert magic == b"TFDSRK01", f"Bad magic {magic!r}"
        f.seek(idx_off)
        idx = json.loads(f.read(sz - 16 - idx_off).decode("utf-8"))
        info = [it for it in idx if it[0].startswith("head|") and it[0].endswith("|tr")][0]
        f.seek(info[3])
        tr6 = np.frombuffer(f.read(info[4]), dtype=np.int16).reshape(info[2]).copy()

    tk, tn, stride = tr6.shape
    src_k = stride // 16
    perm = tensor_core_perm(device)
    quant_args = {"K": 4, "mul1": True}
    chunks = []
    cos_num = cos_da = cos_db = err_sq = ref_sq = 0.0

    for c0 in range(0, tn, 128):
        c1 = min(tn, c0 + 128)
        tc = c1 - c0
        sub = torch.from_numpy(np.ascontiguousarray(tr6[:, c0:c1, :])).to(device=device)
        rec = torch.empty((tk * 16, tc * 16), dtype=torch.float16, device=device)
        ext.reconstruct(rec, sub, src_k, False, True)
        wr = rec.float()
        tiles = wr.reshape(tk, 16, tc, 16).permute(0, 2, 1, 3).reshape(tk * tc, 256)[:, perm].contiguous()
        _, qi = quantize_tiles(tiles, quant_args)
        tr4 = pack_trellis(qi.view(tk, tc, 256), quant_args)
        rec2 = torch.empty((tk * 16, tc * 16), dtype=torch.float16, device=device)
        ext.reconstruct(rec2, tr4, 4, False, True)
        r2 = rec2.float()
        cos_num += float((wr * r2).double().sum().item())
        cos_da += float((wr * wr).double().sum().item())
        cos_db += float((r2 * r2).double().sum().item())
        err_sq += float(((wr - r2) ** 2).double().sum().item())
        ref_sq += float((wr ** 2).double().sum().item())
        chunks.append(tr4.cpu().numpy())
        del sub, rec, wr, tiles, qi, tr4, rec2, r2

    out_tr = np.concatenate(chunks, axis=1)
    cos = cos_num / (np.sqrt(cos_da * cos_db) + 1e-12)
    sqnr = 10.0 * np.log10((ref_sq + 1e-12) / (err_sq + 1e-12))

    raw_bytes = out_tr.tobytes()
    entry = [[info[0], "int16", list(out_tr.shape), 0, len(raw_bytes)]]
    jbytes = json.dumps(entry, separators=(",", ":")).encode("utf-8")
    os.makedirs(os.path.dirname(os.path.abspath(args.out_file)), exist_ok=True)
    with open(args.out_file, "wb") as f:
        f.write(raw_bytes)
        off_idx = f.tell()
        f.write(jbytes)
        f.write(struct.pack("<Q8s", off_idx, b"TFDSRK01"))

    receipt = {
        "rank": args.rank,
        "src_bpw": src_k,
        "dst_bpw": 4,
        "shape": list(out_tr.shape),
        "bytes": len(raw_bytes),
        "weight_cos_sim": round(float(cos), 6),
        "weight_sqnr_db": round(float(sqnr), 3),
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"[head_k4 r{args.rank}] Saved {args.out_file} ({len(raw_bytes)/1e6:.2f} MB) "
          f"cos={cos:.6f} sqnr={sqnr:.2f} dB in {receipt['elapsed_s']}s")

    if args.cal_dump and os.path.exists(args.cal_dump):
        suh_info = [it for it in idx if it[0].startswith("head|") and it[0].endswith("|suh")][0]
        svh_info = [it for it in idx if it[0].startswith("head|") and it[0].endswith("|svh")][0]
        with open(args.in_cache, "rb") as f:
            f.seek(suh_info[3])
            suh = torch.from_numpy(np.frombuffer(f.read(suh_info[4]), dtype=np.float16).copy()).to(device).float()
            f.seek(svh_info[3])
            svh = torch.from_numpy(np.frombuffer(f.read(svh_info[4]), dtype=np.float16).copy()).to(device).float()

        rec_sz = 16 + 4 + 5120 * 2 + 512
        N = args.n_states
        with open(args.cal_dump, "rb") as f:
            f.seek(16)
            arr = np.frombuffer(f.read(N * rec_sz), dtype=np.uint8).reshape(N, rec_sz)
        X = torch.from_numpy(arr[:, 20 : 20 + 10240].copy()).view(torch.bfloat16).float().to(device)
        H = torch.tensor([[1.0]], device=device)
        for _ in range(7):
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = H / (128.0 ** 0.5)
        X_rot = ((X * suh.unsqueeze(0)).reshape(N, 40, 128) @ H).reshape(N, 5120).contiguous()

        top2_6_val = torch.full((N, 2), -1e30, device=device)
        top2_6_id = torch.zeros((N, 2), dtype=torch.long, device=device)
        top2_4_val = torch.full((N, 2), -1e30, device=device)
        top2_4_id = torch.zeros((N, 2), dtype=torch.long, device=device)
        dmax = 0.0
        dsq = 0.0
        cnt = 0
        n_blocks = (tn * 16) // 128

        for b0 in range(0, n_blocks, 16):
            b1 = min(n_blocks, b0 + 16)
            t_lo, t_hi = b0 * 8, b1 * 8
            tc = t_hi - t_lo
            c0, c1 = t_lo * 16, t_hi * 16
            nb = b1 - b0
            rec6 = torch.empty((5120, tc * 16), dtype=torch.float16, device=device)
            rec4 = torch.empty((5120, tc * 16), dtype=torch.float16, device=device)
            ext.reconstruct(rec6, torch.from_numpy(np.ascontiguousarray(tr6[:, t_lo:t_hi, :])).to(device), src_k, False, True)
            ext.reconstruct(rec4, torch.from_numpy(np.ascontiguousarray(out_tr[:, t_lo:t_hi, :])).to(device), 4, False, True)
            z6 = ((X_rot @ rec6.float()).reshape(N, nb, 128) @ H).reshape(N, nb * 128) * svh[c0:c1].unsqueeze(0)
            z4 = ((X_rot @ rec4.float()).reshape(N, nb, 128) @ H).reshape(N, nb * 128) * svh[c0:c1].unsqueeze(0)
            diff = (z6 - z4).abs()
            dmax = max(dmax, float(diff.max().item()))
            dsq += float((diff * diff).double().sum().item())
            cnt += diff.numel()
            v6, i6 = torch.topk(z6, 2, dim=1)
            top2_6_val, idx6 = torch.topk(torch.cat([top2_6_val, v6], 1), 2, dim=1)
            top2_6_id = torch.gather(torch.cat([top2_6_id, i6 + c0], 1), 1, idx6)
            v4, i4 = torch.topk(z4, 2, dim=1)
            top2_4_val, idx4 = torch.topk(torch.cat([top2_4_val, v4], 1), 2, dim=1)
            top2_4_id = torch.gather(torch.cat([top2_4_id, i4 + c0], 1), 1, idx4)
            del rec6, rec4, z6, z4, diff

        agree = (top2_6_id[:, 0] == top2_4_id[:, 0]).cpu().numpy()
        m4 = (top2_4_val[:, 0] - top2_4_val[:, 1]).cpu().numpy()
        sweep = []
        for tau in [0.5, 0.75, 0.85, 1.0, 1.15, 1.25, 1.5, 2.0, 2.85]:
            sel = m4 > tau
            sweep.append({
                "tau": tau,
                "coverage_pct": round(100.0 * float(sel.mean()), 2),
                "fallback_pct": round(100.0 * float((~sel).mean()), 2),
                "exact_pct": round(100.0 * float(agree[sel].mean()), 3) if sel.any() else 100.0,
                "mismatches": int((~agree[sel]).sum()),
            })
        receipt.update({
            "n_states": N,
            "n_logits_evaluated": cnt,
            "logit_rmse": round(float((dsq / cnt) ** 0.5), 5),
            "delta_max": round(float(dmax), 5),
            "provable_2delta_margin": round(float(2.0 * dmax), 5),
            "overall_argmax_agree_pct": round(100.0 * float(agree.mean()), 3),
            "max_mism_margin": round(float(m4[~agree].max()) if (~agree).any() else 0.0, 5),
            "breakeven_fallback_pct": 33.33,
            "margin_sweep": sweep,
        })
        print(f"[head_k4 cal] RMSE={receipt['logit_rmse']} Delta_max={receipt['delta_max']} "
              f"agree={receipt['overall_argmax_agree_pct']}% max_mism_margin={receipt['max_mism_margin']}")

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(receipt, f, indent=2)


if __name__ == "__main__":
    main()
