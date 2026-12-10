#!/usr/bin/env python3
# Copyright 2026 Robert Hattala / Random Llama Software, LLC
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE).
"""
generate_figures.py
Reproducible matplotlib vector figure generator (PDF + 300 DPI PNG) reading
real empirical telemetry from benchmarks/receipts/phase11_to_17_ledger.json
and ../../hf-DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2/artifacts/expert_energy_ranking_25841tok.json.

Generates:
  1. figures/fig1_effective_iron_progression.{pdf,png}
  2. figures/fig2_zipf_hot64_energy.{pdf,png}
  3. figures/fig3_coupled_ablation_ladder.{pdf,png}
  4. figures/fig4_ram_vs_prefill_pareto.{pdf,png}
"""
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER_DIR = pathlib.Path(__file__).resolve().parent
REPO_DIR = PAPER_DIR.parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

LEDGER_PATH = REPO_DIR / "benchmarks" / "receipts" / "phase11_to_17_ledger.json"
ENERGY_PATH = REPO_DIR.parent / "hf-DeepSeek-V4.1-Flash-EAQ216-HotBP-TP2" / "artifacts" / "expert_energy_ranking_25841tok.json"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

PAL = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "purple": "#6D28D9",
    "green": "#15803D",
}


def save_both(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)
    print(f"Wrote {stem}.pdf and {stem}.png")


def make_fig1(ledger):
    stages = ledger["phase_progression"]
    labels = [s["short_label"] for s in stages]
    x = np.arange(len(labels))
    iron = 7.752

    mar = [s["maritime_tps"] * iron for s in stages]
    raft = [s["raft_tps"] * iron for s in stages]
    code = [s["code200_gauntlet_tps"] * iron for s in stages]
    js = [s["json384_tps"] * iron for s in stages]
    c4 = [s["c4_steady_tps"] * iron for s in stages]
    c8 = [s["c8_steady_tps"] * iron for s in stages]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)

    ax1.axhline(546.0, color=PAL["crimson"], lw=1.6, ls="--", label="Physical Wire Limit (546 GB/s)")
    ax1.axhline(1000.0, color=PAL["slate"], lw=1.1, ls=":", label="1,000 GB/s Milestone")
    ax1.plot(x, mar, "o-", color=PAL["navy"], lw=2.0, ms=5.5, label="C1 Maritime Prose (512)")
    ax1.plot(x, raft, "s-", color=PAL["teal"], lw=2.0, ms=5.5, label="C1 Raft Prose (200)")
    ax1.plot(x, code, "^-", color=PAL["amber"], lw=2.0, ms=6.0, label="C1 Code (code200)")
    ax1.plot(x, js, "D-", color=PAL["purple"], lw=2.0, ms=5.2, label="C1 Structured JSON (384)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=24, ha="right")
    ax1.set_ylabel("Effective Cluster Bandwidth (GB/s)")
    ax1.set_title("(a) Single-Stream (C1) Effective Iron vs. Wire Limit")
    ax1.set_ylim(350, 1460)
    ax1.legend(loc="upper left", fontsize=7.4, frameon=True, framealpha=0.94)
    ax1.annotate(f"{js[-1]:.0f} GB/s\n({js[-1]/546:.2f}x wire)", xy=(x[-1], js[-1]),
                 xytext=(x[-1]-2.1, js[-1]-155), fontsize=7.6, fontweight="bold", color=PAL["purple"],
                 arrowprops=dict(arrowstyle="->", color=PAL["purple"], lw=1.0))
    mia = ledger.get("mia1017_transfer_receipt") or {}
    if mia.get("code200_effective_iron_gbs"):
        mia_bw = float(mia["code200_effective_iron_gbs"])
        ax1.scatter([x[-1]], [mia_bw], marker="*", s=130, color=PAL["crimson"], zorder=6,
                    label=f"T7-Mia1017 Code ({mia.get('code200_gauntlet_tps')} tok/s)")
        ax1.annotate(f"Mia-1017 Code\n{mia_bw:.0f} GB/s ({mia_bw/546:.2f}x)", xy=(x[-1], mia_bw),
                     xytext=(x[-1]-2.45, mia_bw+55), fontsize=7.6, fontweight="bold", color=PAL["crimson"],
                     arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.0))
        ax1.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.94)

    ax2.axhline(546.0, color=PAL["crimson"], lw=1.6, ls="--", label="Physical LPDDR5x Limit (546 GB/s)")
    ax2.plot(x, c4, "s-", color=PAL["teal"], lw=2.2, ms=6.0, label="Steady C4 (4 Concurrent Prose)")
    ax2.plot(x, c8, "o-", color=PAL["green"], lw=2.2, ms=6.0, label="Steady C8 (8 Concurrent Prose)")
    ax2.fill_between(x, 546.0, c8, color=PAL["green"], alpha=0.08)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=24, ha="right")
    ax2.set_ylabel("Effective Cluster Bandwidth (GB/s)")
    ax2.set_title("(b) Concurrent Cluster Effective Iron (C4 & C8)")
    ax2.set_ylim(400, 2550)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax2.annotate(f"{c8[-1]:.0f} GB/s\n({c8[-1]/546:.2f}x wire)", xy=(x[-1], c8[-1]),
                 xytext=(x[-1]-2.3, c8[-1]+140), fontsize=7.8, fontweight="bold", color=PAL["green"],
                 arrowprops=dict(arrowstyle="->", color=PAL["green"], lw=0.9))

    fig.tight_layout()
    save_both(fig, "fig1_effective_iron_progression")


def make_fig2(energy):
    mean_c = np.array(energy["cumulative_mean_curve_384"]) * 100.0
    min_c = np.array(energy["cumulative_min_curve_384"]) * 100.0
    max_c = np.array(energy["cumulative_max_curve_384"]) * 100.0
    per_l = np.array(energy["per_layer_top64_share"]) * 100.0
    k = np.arange(1, len(mean_c) + 1)
    uniform = 100.0 * k / 384.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9))

    ax1.fill_between(k, min_c, max_c, color=PAL["teal"], alpha=0.22, label="Min–Max across 40 MoE Layers")
    ax1.plot(k, mean_c, color=PAL["navy"], lw=2.2, label="Mean Cumulative $\\sum w^2$ Energy (40L)")
    ax1.plot(k, uniform, color=PAL["slate"], lw=1.3, ls="--", label="Uniform Routing Reference ($k/384$)")
    ax1.axvline(64, color=PAL["crimson"], lw=1.4, ls=":")
    ax1.scatter([64], [mean_c[63]], color=PAL["crimson"], zorder=5, s=42)
    mean64 = energy["mean_hot_w2_share"] * 100.0
    ax1.annotate(
        f"Top-64 (16.7% experts)\n{mean64:.2f}% energy\n(min {min_c[63]:.1f}%, max {max_c[63]:.1f}%)",
        xy=(64, mean_c[63]), xytext=(115, 52),
        fontsize=8.2, fontweight="bold", color=PAL["crimson"],
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PAL["crimson"], alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=1.1),
    )
    ax1.set_xlabel("Top-$k$ Ranked Routed Experts per Layer ($E = 384$)")
    ax1.set_ylabel("Cumulative Squared Router Energy $\\sum w^2$ (%)")
    ax1.set_title("(a) Zipf Energy Concentration (25,841 Zero-Leak Tokens)")
    ax1.set_xlim(1, 384)
    ax1.set_ylim(0, 102)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    layers = np.arange(len(per_l))
    bars = ax2.bar(layers, per_l, color=PAL["teal"], alpha=0.82, width=0.78)
    for idx in (0, 1, 37, 38, 39):
        bars[idx].set_color(PAL["amber"])
    ax2.axhline(mean64, color=PAL["navy"], lw=1.5, ls="--", label=f"40-Layer Mean ({mean64:.2f}%)")
    ax2.set_xlabel("MoE Layer Index ($0 \\dots 39$)")
    ax2.set_ylabel("Top-64 Routed Energy Share (%)")
    ax2.set_title("(b) Per-Layer Top-64 Energy (Amber = Boundary / MTP Tap Layers)")
    ax2.set_ylim(50, 82)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_both(fig, "fig2_zipf_hot64_energy")


def make_fig3(ledger):
    lad = ledger["coupled_ablation_ladder"]
    labels = [r["tag"] for r in lad]
    x = np.arange(len(labels))
    mar = [r["maritime_tps"] for r in lad]
    raft = [r["raft_tps"] for r in lad]
    js = [r["json384_tps"] for r in lad]
    saved = [r["coal_saved_pct"] for r in lad]

    fig, ax1 = plt.subplots(figsize=(10.5, 4.2))
    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)

    ax2.bar(x, saved, width=0.52, color=PAL["slate"], alpha=0.18, label="Unique Routed Experts Pruned (%)")
    ax1.plot(x, mar, "o-", color=PAL["navy"], lw=2.1, ms=5.5, label="Maritime prose512 (tok/s)")
    ax1.plot(x, raft, "s-", color=PAL["teal"], lw=2.1, ms=5.5, label="Raft prose200 (tok/s)")
    ax1.plot(x, js, "D-", color=PAL["purple"], lw=2.1, ms=5.2, label="Peak JSON 384 (tok/s)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=26, ha="right")
    ax1.set_ylabel("Solo Decode Throughput (tok/s)")
    ax2.set_ylabel("Unique Routed Experts Eliminated (%)", color=PAL["slate"])
    ax1.set_ylim(60, 175)
    ax2.set_ylim(0, 52)
    ax1.set_title("Phase 16–17.1 Coupled Ablation Ladder: Throughput vs. Unique Expert DRAM Reduction")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_both(fig, "fig3_coupled_ablation_ladder")


def make_fig4(ledger):
    pts = ledger["ram_prefill_pareto"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9))

    for p in pts:
        col = PAL[p["color"]]
        mk = p["marker"]
        ax1.scatter(p["post_972k_free_ram_gib"], p["cold_32k_prefill_tps"], s=95, color=col, marker=mk, zorder=5)
        ax1.annotate(p["label"], (p["post_972k_free_ram_gib"], p["cold_32k_prefill_tps"]),
                     textcoords="offset points", xytext=tuple(p["offset_a"]), fontsize=8.0, color=col, fontweight="bold")
        ax2.scatter(p["post_972k_free_ram_gib"], p["c8_steady_tps"], s=95, color=col, marker=mk, zorder=5)
        ax2.annotate(p["label"], (p["post_972k_free_ram_gib"], p["c8_steady_tps"]),
                     textcoords="offset points", xytext=tuple(p["offset_b"]), fontsize=8.0, color=col, fontweight="bold")

    ax1.set_xlabel("Post-972K Free Unified RAM on Head Node (GiB)")
    ax1.set_ylabel("Cold 32K Prefill Throughput (tok/s)")
    ax1.set_title("(a) Memory Headroom vs. Cold 32K Prefill Speed")
    ax1.set_xlim(2.5, 18.5)
    ax1.set_ylim(2240, 2760)

    ax2.set_xlabel("Post-972K Free Unified RAM on Head Node (GiB)")
    ax2.set_ylabel("Steady C8 Aggregate Decode (tok/s)")
    ax2.set_title("(b) Memory Headroom vs. 8-Stream Cluster Decode")
    ax2.set_xlim(2.5, 18.5)
    ax2.set_ylim(195, 305)

    fig.tight_layout()
    save_both(fig, "fig4_ram_vs_prefill_pareto")


def main():
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    energy = json.loads(ENERGY_PATH.read_text(encoding="utf-8"))
    make_fig1(ledger)
    make_fig2(energy)
    make_fig3(ledger)
    make_fig4(ledger)


if __name__ == "__main__":
    main()
