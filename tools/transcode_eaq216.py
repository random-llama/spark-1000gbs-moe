#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
"""
transcode_eaq216.py
Energy-Weighted Asymmetric Quantization (EAQ-2.16) + Hot-64 Dual-Plane Shadow
Transcoder for EXL3 RankCache shards (TFDSRK01 format).

Streams a 3.0-bpw EXL3 RankCache shard on GPU and produces a unified EAQ-2.16 +
Hot-64 Dual-Plane shard without downloading BF16 base weights:
  - Preserves exact suh / svh Hadamard scaling vectors verbatim.
  - Keeps Top-64 hottest routed experts per layer (ranked by empirical sum(w^2),
    carrying 69.63% of routing energy) at exact 3.0 bpw (K=3).
  - Compresses the 320 cold tail experts per layer (83.3% of routed experts)
    from K=3 -> K=2 (2.0 bpw) via our Hadamard-domain BEAM=32/64 Viterbi kernel
    (kernels/k2_transcode_eaq216.cu) or exllamav3 quantize_tiles.
  - Optionally appends 2.0-bpw Dual-Plane shadow slots (hot_shadow.0..63) for
    the Top-64 hot experts so speculative tail hits execute at 2.0 bpw via
    dsv41_coupled_moe_routing_kernel (HotBP=1..3).
"""
import argparse
import ctypes
import json
import math
import os
import pathlib
import re
import struct
import time

import numpy as np
import torch

# EXL3 16x16 tensor-core tile permutation map
T_MAP = [
    [ 15,239,207,175,143,111, 79, 47, 11,235,203,171,139,107, 75, 43],
    [ 14,238,206,174,142,110, 78, 46, 10,234,202,170,138,106, 74, 42],
    [  7,231,199,167,135,103, 71, 39,  3,227,195,163,131, 99, 67, 35],
    [  6,230,198,166,134,102, 70, 38,  2,226,194,162,130, 98, 66, 34],
    [255,223,191,159,127, 95, 63, 31,251,219,187,155,123, 91, 59, 27],
    [254,222,190,158,126, 94, 62, 30,250,218,186,154,122, 90, 58, 26],
    [247,215,183,151,119, 87, 55, 23,243,211,179,147,115, 83, 51, 19],
    [246,214,182,150,118, 86, 54, 22,242,210,178,146,114, 82, 50, 18],
    [ 13,237,205,173,141,109, 77, 45,  9,233,201,169,137,105, 73, 41],
    [ 12,236,204,172,140,108, 76, 44,  8,232,200,168,136,104, 72, 40],
    [  5,229,197,165,133,101, 69, 37,  1,225,193,161,129, 97, 65, 33],
    [  4,228,196,164,132,100, 68, 36,  0,224,192,160,128, 96, 64, 32],
    [253,221,189,157,125, 93, 61, 29,249,217,185,153,121, 89, 57, 25],
    [252,220,188,156,124, 92, 60, 28,248,216,184,152,120, 88, 56, 24],
    [245,213,181,149,117, 85, 53, 21,241,209,177,145,113, 81, 49, 17],
    [244,212,180,148,116, 84, 52, 20,240,208,176,144,112, 80, 48, 16],
]

EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\|([^|]+\|[^|]+)\|(tr|suh|svh)$")
MTP_EXP_RE = re.compile(r"^mtp\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\|.*\|(tr|suh|svh)$")


def read_rk_index(path: pathlib.Path):
    with open(path, "rb") as f:
        sz = os.path.getsize(path)
        f.seek(sz - 16)
        idx_off, magic = struct.unpack("<Q8s", f.read(16))
        if magic != b"TFDSRK01":
            raise ValueError(f"Expected TFDSRK01 magic, got {magic!r}")
        f.seek(idx_off)
        return json.loads(f.read(sz - 16 - idx_off).decode("utf-8")), idx_off


def unpack_exl3_mul1_exllamav3(raw_bytes: bytes, kt: int, nt: int, src_k: int, device: torch.device):
    """Unpack EXL3 mul1 trellis into Hadamard-rotated [K, N] FP16 tensor via MIT exllamav3_ext."""
    import exllamav3_ext as ext

    tr = np.frombuffer(raw_bytes, dtype=np.int16).reshape(kt, nt, src_k * 16).copy()
    sub = torch.from_numpy(tr).to(device=device)
    rec = torch.empty((kt * 16, nt * 16), dtype=torch.float16, device=device)
    ext.reconstruct(rec, sub, src_k, False, True)
    return rec


def main():
    ap = argparse.ArgumentParser(description="EAQ-2.16 Cold-320 + Hot-64 Dual-Plane EXL3 GPU Transcoder")
    ap.add_argument("--in-cache", required=True, help="Source TFDSRK01 shard (e.g. rank0of2.bin)")
    ap.add_argument("--out-cache", required=True, help="Output EAQ-2.16 + HotBP shard")
    ap.add_argument("--hot64-json", required=True, help="Per-layer sum(w^2) energy ranking JSON")
    ap.add_argument("--lib-k2", required=True, help="Path to compiled libk2_transcode_eaq216.so")
    ap.add_argument("--beam", type=int, default=64, choices=[32, 64], help="Viterbi beam width (32 or 64)")
    ap.add_argument("--build-hot-shadow", action="store_true", help="Also append Hot-64 K=2 Dual-Plane shadow slots")
    ap.add_argument("--transcode-mtp-k2", action="store_true", help="Also emit 2.0-bpw MTP routed expert overlays")
    ap.add_argument("--verify-stride", type=int, default=512, help="Measure SQNR every N transcoded matrices")
    args = ap.parse_args()

    t_start = time.time()
    device = torch.device("cuda:0")
    hot_info = json.loads(pathlib.Path(args.hot64_json).read_text())
    hot_lists = {int(k): v for k, v in hot_info["per_layer_hot"].items()}
    hot_pos = {li: {eid: pos for pos, eid in enumerate(lst)} for li, lst in hot_lists.items()}
    print(f"[eaq216] Loaded Top-{hot_info['hot_k']} hot experts/layer "
          f"(mean sum(w^2) share = {hot_info['mean_hot_w2_share']*100:.2f}%)")

    t_to_rc = np.zeros(256, dtype=np.uint8)
    for r in range(16):
        for c in range(16):
            t_to_rc[T_MAP[r][c]] = r * 16 + c

    vit = ctypes.CDLL(args.lib_k2)
    vit.set_rc_table(t_to_rc.ctypes.data_as(ctypes.c_void_p))
    launch_vit = vit.launch_k2_beam64 if args.beam == 64 else vit.launch_k2_beam32
    stream = torch.cuda.current_stream().cuda_stream

    def transcode_to_k2(raw_bytes: bytes, kt: int, nt: int, src_k: int, do_verify: bool):
        d_wrot = unpack_exl3_mul1_exllamav3(raw_bytes, kt, nt, src_k, device)
        tiles = d_wrot.view(kt, 16, nt, 16).permute(0, 2, 1, 3).contiguous().view(-1, 256)
        d_out = torch.empty((kt * nt, 16), dtype=torch.int32, device=device)
        launch_vit(
            ctypes.c_void_p(tiles.data_ptr()),
            ctypes.c_void_p(d_out.data_ptr()),
            ctypes.c_int(kt * nt),
            ctypes.c_void_p(stream),
        )
        torch.cuda.synchronize()
        raw_out = d_out.cpu().numpy().tobytes()
        sqnr = None
        if do_verify:
            d_w2 = unpack_exl3_mul1_exllamav3(raw_out, kt, nt, 2, device)
            wf, w2f = d_wrot.float(), d_w2.float()
            sqnr = 10.0 * math.log10(((wf * wf).mean().item()) / (((wf - w2f) ** 2).mean().item() + 1e-12))
        return raw_out, sqnr

    in_path = pathlib.Path(args.in_cache)
    out_path = pathlib.Path(args.out_cache)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_suffix(".bin.tmp")
    idx, orig_bytes = read_rk_index(in_path)

    new_idx = []
    hot_queue = []
    cur_off = 0
    cold_done = 0
    sqnrs = []

    with open(in_path, "rb", buffering=16 * 1024 * 1024) as fin, open(tmp_out, "wb", buffering=16 * 1024 * 1024) as fout:
        for key, dt, sh, off, nb in idx:
            fin.seek(off)
            me = EXPERT_RE.match(key)
            if me:
                li, eid, proj, pmid, pkind = int(me.group(1)), int(me.group(2)), me.group(3), me.group(4), me.group(5)
                is_hot = eid in hot_pos.get(li, {})
                if is_hot and args.build_hot_shadow:
                    hot_queue.append((li, hot_pos[li][eid], proj, pmid, pkind, dt, sh, off, nb))
                if (not is_hot) and pkind == "tr" and (sh[2] // 16) > 2:
                    raw = fin.read(nb)
                    kt, nt, w16 = sh
                    out_b, sq = transcode_to_k2(raw, kt, nt, w16 // 16, do_verify=(cold_done % args.verify_stride == 0))
                    if sq is not None:
                        sqnrs.append(sq)
                    fout.write(out_b)
                    new_idx.append([key, dt, [kt, nt, 32], cur_off, len(out_b)])
                    cur_off += len(out_b)
                    cold_done += 1
                    continue

            mm = MTP_EXP_RE.match(key) if args.transcode_mtp_k2 else None
            if mm:
                mpkind = mm.group(4)
                k2_key = key.replace(".ffn.experts.", ".ffn.experts_k2.", 1)
                if mpkind == "tr" and (sh[2] // 16) > 2:
                    raw = fin.read(nb)
                    kt, nt, w16 = sh
                    out_b, _ = transcode_to_k2(raw, kt, nt, w16 // 16, do_verify=False)
                    # Keep verbatim original AND emit experts_k2 trellis entry
                    fout.write(raw)
                    new_idx.append([key, dt, sh, cur_off, nb])
                    cur_off += nb
                    fout.write(out_b)
                    new_idx.append([k2_key, dt, [kt, nt, 32], cur_off, len(out_b)])
                    cur_off += len(out_b)
                    continue
                if mpkind in ("suh", "svh"):
                    # Keep verbatim original AND emit zero-copy alias index entry for experts_k2 scales
                    raw = fin.read(nb)
                    fout.write(raw)
                    new_idx.append([key, dt, sh, cur_off, nb])
                    new_idx.append([k2_key, dt, sh, cur_off, nb])
                    cur_off += nb
                    continue

            rem = nb
            while rem > 0:
                chunk = fin.read(min(rem, 16 * 1024 * 1024))
                fout.write(chunk)
                rem -= len(chunk)
            new_idx.append([key, dt, sh, cur_off, nb])
            cur_off += nb

        if args.build_hot_shadow and hot_queue:
            print(f"[eaq216] Appending Hot-64 K=2 Dual-Plane shadow ({len(hot_queue)} entries)...", flush=True)
            for li, hslot, proj, pmid, pkind, dt, sh, off, nb in hot_queue:
                fin.seek(off)
                raw = fin.read(nb)
                sh_key = f"layers.{li}.ffn.hot_shadow.{hslot}.{proj}|{pmid}|{pkind}"
                if pkind == "tr":
                    kt, nt, w16 = sh
                    out_b, _ = transcode_to_k2(raw, kt, nt, w16 // 16, do_verify=False)
                    fout.write(out_b)
                    new_idx.append([sh_key, dt, [kt, nt, 32], cur_off, len(out_b)])
                    cur_off += len(out_b)
                else:
                    fout.write(raw)
                    new_idx.append([sh_key, dt, sh, cur_off, nb])
                    cur_off += nb

        idx_bytes = json.dumps(new_idx, separators=(",", ":")).encode("utf-8")
        fout.write(idx_bytes)
        fout.write(struct.pack("<Q8s", cur_off, b"TFDSRK01"))
        fout.flush()
        os.fsync(fout.fileno())

    os.replace(tmp_out, out_path)
    mean_sqnr = float(np.mean(sqnrs)) if sqnrs else 0.0
    print(f"[eaq216] DONE in {(time.time()-t_start)/60:.2f} min | {out_path.name}: "
          f"{orig_bytes/1e9:.2f} -> {cur_off/1e9:.2f} GB | cold_mats={cold_done} | mean_SQNR={mean_sqnr:.2f} dB")


if __name__ == "__main__":
    main()
