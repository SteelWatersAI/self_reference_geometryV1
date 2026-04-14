#!/usr/bin/env python3
"""
figures/fig_bos_sink.py
Figure 6: BOS sink scaling.
Reads from results/tables/bos_sink_summary.csv (already computed).
Three panels:
  1. Full layer profile all 3 scales
  2. BOS at A-OPL (bar)
  3. 405B L120-L125 breakdown
"""

import csv, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

os.makedirs("results/figures", exist_ok=True)

BG        = "#FFFFFF"
BG_PANEL  = "#F8F9FA"
GRID_COL  = "#E9ECEF"
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"

MODEL_COLORS = {
    "llama-3-8b":   "#56B4E9",
    "llama-3-70b":  "#009E73",
    "llama-3-405b": "#D55E00",
}
MODEL_LABELS = {
    "llama-3-8b":   "LLaMA 3  8B",
    "llama-3-70b":  "LLaMA 3  70B",
    "llama-3-405b": "LLaMA 3  405B",
}
OPL    = {"llama-3-8b": 3, "llama-3-70b": 9, "llama-3-405b": 13}
MODELS = ["llama-3-8b", "llama-3-70b", "llama-3-405b"]


def load_csv():
    path = "results/tables/bos_sink_summary.csv"
    profiles = {m: {} for m in MODELS}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            model = row['model']
            layer = int(row['layer'])
            val   = float(row['mean_bos_attention'])
            if model in profiles:
                profiles[model][layer] = val
    return profiles


def main():
    print("Loading BOS sink data from CSV...")
    profiles = load_csv()
    for m, p in profiles.items():
        print(f"  {m}: {len(p)} layers, "
              f"L{OPL[m]}={p.get(OPL[m], 'N/A'):.4f}")

    fig = plt.figure(figsize=(16, 6), facecolor=BG,
                     layout='constrained')
    fig.suptitle(
        'BOS Sink Saturation — Mean Head BOS Attention Across Layers',
        color=TEXT_MAIN, fontsize=13, fontweight='bold')

    gs = GridSpec(1, 3, figure=fig,
                  width_ratios=[2.2, 0.8, 0.9])

    # ── Panel 1: Full layer profile ───────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(BG_PANEL)
    ax1.grid(True, color=GRID_COL, linewidth=1.0, zorder=0)
    ax1.set_axisbelow(True)
    ax1.axhline(0.98, color='#AAAAAA', linewidth=0.8,
                linestyle='--', alpha=0.5, zorder=1)
    ax1.text(1, 0.982, 'BOS saturation (0.98)',
             color='#AAAAAA', fontsize=7.5, va='bottom')

    for model in MODELS:
        prof   = profiles[model]
        layers = sorted(prof.keys())
        vals   = [prof[l] for l in layers]
        opl    = OPL[model]
        color  = MODEL_COLORS[model]

        ax1.plot(layers, vals, color=color, linewidth=2.0,
                 label=MODEL_LABELS[model], zorder=3,
                 solid_capstyle='round')
        if opl in prof:
            ax1.scatter([opl], [prof[opl]],
                        color=color, s=90, zorder=5,
                        edgecolors='white', linewidths=0.8)
            ax1.axvline(opl, color=color, linewidth=0.8,
                        linestyle=':', alpha=0.4, zorder=1)
            ax1.text(opl + 0.5, prof[opl] + 0.005,
                     f'L{opl}\n{prof[opl]:.2f}',
                     color=color, fontsize=7, va='bottom')

    ax1.set_xlabel('Layer', color=TEXT_MUTED,
                   fontsize=10, fontweight='bold')
    ax1.set_ylabel('Mean BOS attention',
                   color=TEXT_MUTED, fontsize=10, fontweight='bold')
    ax1.set_title('BOS attention across all layers',
                  color=TEXT_MAIN, fontsize=11, fontweight='bold')
    ax1.set_ylim(0, 1.08)
    ax1.tick_params(colors=TEXT_MUTED, labelsize=9)
    for spine in ax1.spines.values():
        spine.set_color('#DEE2E6'); spine.set_linewidth(1.2)
    ax1.legend(fontsize=9, frameon=True,
               edgecolor='#DEE2E6', loc='lower right')

    # ── Panel 2: OPL bar chart ────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(BG_PANEL)
    ax2.grid(True, color=GRID_COL, linewidth=1.0,
             axis='y', zorder=0)
    ax2.set_axisbelow(True)

    opl_vals   = []
    opl_labels = []
    opl_colors = []
    for model in MODELS:
        opl  = OPL[model]
        val  = profiles[model].get(opl)
        if val is not None:
            opl_vals.append(val)
            opl_labels.append(f"{MODEL_LABELS[model]}\nL{opl}")
            opl_colors.append(MODEL_COLORS[model])

    bars = ax2.bar(range(len(opl_vals)), opl_vals,
                   color=opl_colors, alpha=0.85, width=0.55,
                   edgecolor='white', linewidth=0.5, zorder=3)
    for i, (bar, val) in enumerate(zip(bars, opl_vals)):
        ax2.text(i, val + 0.008, f'{val:.3f}',
                 ha='center', va='bottom', fontsize=10,
                 color=TEXT_MAIN, fontweight='bold')

    ax2.set_xticks(range(len(opl_labels)))
    ax2.set_xticklabels(opl_labels, fontsize=8, color=TEXT_MUTED)
    ax2.set_ylabel('Mean BOS attention', color=TEXT_MUTED,
                   fontsize=9, fontweight='bold')
    ax2.set_title('At early proximity layer (L3/L9/L13)',
                  color=TEXT_MAIN, fontsize=10, fontweight='bold')
    ax2.set_ylim(0, 1.12)
    ax2.tick_params(colors=TEXT_MUTED, labelsize=8)
    for spine in ax2.spines.values():
        spine.set_color('#DEE2E6'); spine.set_linewidth(1.2)

    # ── Panel 3: 405B L120-L125 breakdown ────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(BG_PANEL)
    ax3.grid(True, color=GRID_COL, linewidth=1.0,
             axis='y', zorder=0)
    ax3.set_axisbelow(True)

    prof_405  = profiles["llama-3-405b"]
    bd_layers = [120, 121, 122, 123, 124, 125]
    bd_vals   = [prof_405.get(l) for l in bd_layers]
    bd_colors = ['#D55E00' if l == 125 else
                 '#E8956D' if l == 124 else '#CCCCCC'
                 for l in bd_layers]

    valid = [(l, v, c) for l, v, c in
             zip(bd_layers, bd_vals, bd_colors) if v is not None]
    if valid:
        ls, vs, cs = zip(*valid)
        bars3 = ax3.bar(range(len(vs)), vs,
                        color=cs, alpha=0.88, width=0.6,
                        edgecolor='white', linewidth=0.5, zorder=3)
        for i, (bar, val) in enumerate(zip(bars3, vs)):
            ax3.text(i, val + 0.008, f'{val:.3f}',
                     ha='center', va='bottom', fontsize=9,
                     color=TEXT_MAIN, fontweight='bold')
        ax3.set_xticks(range(len(ls)))
        ax3.set_xticklabels([f'L{l}' for l in ls],
                            fontsize=9, color=TEXT_MUTED)

    # Text box at top center showing the drop
    if 13 in prof_405 and 125 in prof_405:
        ax3.text(0.5, 0.97,
                 f'L13: {prof_405[13]:.3f} \u2192 L125: {prof_405[125]:.3f}',
                 transform=ax3.transAxes,
                 color='#D55E00', fontsize=8.5, fontweight='bold',
                 ha='center', va='top',
                 bbox=dict(boxstyle='round,pad=0.3',
                           facecolor='#FFF3E0',
                           edgecolor='#D55E00', alpha=0.9))

    ax3.set_ylabel('Mean BOS attention', color=TEXT_MUTED,
                   fontsize=9, fontweight='bold')
    ax3.set_title('405B — L120–L125 breakdown',
                  color=TEXT_MAIN, fontsize=10, fontweight='bold')
    ax3.set_ylim(0, 1.15)
    ax3.tick_params(colors=TEXT_MUTED, labelsize=8)
    for spine in ax3.spines.values():
        spine.set_color('#DEE2E6'); spine.set_linewidth(1.2)

    fig.text(
        0.5, -0.03,
        'BOS token = position 0  ·  '
        'Mean over all attention heads and non-BOS query positions  ·  '
        'A-specific proximity layers (L3/L9/L13) marked with dot and dotted line  ·  '
        'Data from outputs/attention_raw/ HDF5 files',
        color=TEXT_MUTED, fontsize=8,
        ha='center', style='italic')

    fig.savefig("results/figures/fig_bos_sink.png",
                dpi=300, bbox_inches='tight', facecolor=BG)
    fig.savefig("results/figures/fig_bos_sink.pdf",
                bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print("Saved: results/figures/fig_bos_sink.png + .pdf")


if __name__ == '__main__':
    main()