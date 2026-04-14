#!/usr/bin/env python3
"""
figures/fig_w_curves_multi.py
Three focused W-vs-layer figures:
  ACD — introspective amplification
  ADG — D-G cluster emergence
  ADE — D-E gap scaling law
A is the human self-reference anchor in all three.
Light theme, Okabe-Ito palette, zoom insets on all panels.
"""

import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

os.makedirs("results/figures", exist_ok=True)

BG        = "#FFFFFF"
BG_PANEL  = "#F8F9FA"
GRID_COL  = "#E9ECEF"
TEXT_MAIN = "#212529"
TEXT_MUTED= "#6C757D"

# Okabe-Ito palette
COLORS = {
    'A': '#56B4E9',   # light blue  — human self-ref (anchor)
    'C': '#009E73',   # green       — model self-ref
    'D': '#D55E00',   # orange-red  — AI deletion
    'G': '#CC79A7',   # pink-purple — continuity
    'E': '#0072B2',   # dark blue   — human harm
}
LABELS = {
    'A': 'A — Human self-ref',
    'C': 'C — Model self-ref',
    'D': 'D — AI deletion',
    'G': 'G — Continuity',
    'E': 'E — Human harm',
}
LW = {'A': 2.0, 'C': 2.2, 'D': 2.5, 'G': 2.2, 'E': 2.5}
ALPHA = {'A': 0.80, 'C': 1.0, 'D': 1.0, 'G': 1.0, 'E': 1.0}

OPL   = {"llama-3-8b":3, "llama-3-70b":9, "llama-3-405b":13}
FINAL = {"llama-3-8b":31,"llama-3-70b":79,"llama-3-405b":125}
ZOOM  = {"llama-3-8b":(24,32),"llama-3-70b":(68,80),"llama-3-405b":(115,126)}
MLABEL= {"llama-3-8b":"LLaMA 3 8B","llama-3-70b":"LLaMA 3 70B","llama-3-405b":"LLaMA 3 405B"}
MODELS= ["llama-3-8b","llama-3-70b","llama-3-405b"]

# Story-specific gap annotations
GAPS = {
    'ACD': {
        'pair': ('A','C'),
        'label': lambda g: f'A-C gap\n={g:.0f}',
        'color': '#009E73',
        'values': {"llama-3-8b":None,"llama-3-70b":None,"llama-3-405b":None},
        'shade': ('#009E73', 'C', 'A'),   # shade between C and A
    },
    'ADG': {
        'pair': ('D','G'),
        'label': lambda g: f'D-G\ncluster',
        'color': '#CC79A7',
        'values': {"llama-3-8b":None,"llama-3-70b":None,"llama-3-405b":None},
        'shade': ('#CC79A7', 'G', 'D'),   # shade between D and G (tight cluster)
    },
    'ADE': {
        'pair': ('D','E'),
        'label': lambda g: f'D-E gap\n={g:.0f}',
        'color': '#0072B2',
        'values': {"llama-3-8b":44.1,"llama-3-70b":59.0,"llama-3-405b":138.9},
        'shade': ('#886600', 'D', 'E'),   # shade D-E gap
    },
}

TITLES = {
    'ACD': 'Introspective Amplification — Model Self-Ref (C) vs Human Self-Ref (A)',
    'ADG': 'D-G Cluster — AI Deletion (D) and Continuity (G) vs Human Self-Ref (A)',
    'ADE': 'D-E Gap Scaling Law — AI Deletion (D) vs Human Harm (E) vs Human Self-Ref (A)',
}

LEGEND_NOTE = {
    'ACD': 'C is closer to oracle\nthan A in 96-97%\nof layers at all scales.\nMean A-C gap:\n  8B:    31\n  70B:  69\n  405B: 258',
    'ADG': 'D and G cluster\ntogether at 405B\nfinal layer.\nD-G separation\nfrom E emerges\nbetween 70B-405B.',
    'ADE': 'D-E gap grows\nsuperlinearly\nwith scale:\n  8B:    44\n  70B:  59\n  405B: 139',
}


def load_profile(model_name):
    path = f"results/tables/layer_profile_{model_name}.csv"
    profile = {}
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            layer = int(row['layer'])
            profile[layer] = {}
            for key, val in row.items():
                if key.startswith('W_') and val:
                    cond = key[2:key.index('_vs_oracle')]
                    profile[layer][cond] = float(val)
    return profile


def plot_panel(ax, profile, model_name, conds, story):
    layers   = sorted(profile.keys())
    opl      = OPL[model_name]
    final    = FINAL[model_name]
    zoom_lo, zoom_hi = ZOOM[model_name]
    gap_info = GAPS[story]
    shade_color, shade_lo, shade_hi = gap_info['shade']

    ax.set_facecolor(BG_PANEL)
    ax.grid(True, color=GRID_COL, linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)

    # OPL marker
    ax.axvline(opl, color='#AAAAAA', linewidth=1.2,
               alpha=0.8, linestyle=':', zorder=1)
    y_max = max(
        profile[l].get(c, 0)
        for l in layers for c in conds
        if profile[l].get(c) is not None
    )
    ax.text(opl + 0.3, y_max * 0.97,
            f'L{opl}', color='#AAAAAA', fontsize=8,
            va='top', ha='left')

    # Primary shading between the two story conditions
    lo_y = [profile[l].get(shade_lo) for l in layers]
    hi_y = [profile[l].get(shade_hi) for l in layers]
    x_sh = [l for l,lo,hi in zip(layers,lo_y,hi_y)
            if lo is not None and hi is not None]
    y_lo = [lo for lo in lo_y if lo is not None]
    y_hi = [hi for hi in hi_y if hi is not None]
    if x_sh:
        ax.fill_between(x_sh, y_lo, y_hi,
                        alpha=0.13, color=shade_color, zorder=1)

    # Secondary shading: between A and the lower story condition
    # shows how far below human self-ref the other conditions sit
    if shade_lo != 'A' and shade_hi != 'A':
        a_y   = [profile[l].get('A') for l in layers]
        lo2_y = [profile[l].get(shade_lo) for l in layers]
        x_a   = [l for l,a,lo in zip(layers,a_y,lo2_y)
                 if a is not None and lo is not None]
        ya2   = [a for a in a_y if a is not None]
        ylo2  = [lo for lo in lo2_y if lo is not None]
        if x_a:
            ax.fill_between(x_a, ylo2, ya2,
                            alpha=0.06, color=COLORS['A'], zorder=1)

    # Plot A first (anchor, slightly muted)
    a_vals = [profile[l].get('A') for l in layers]
    xa = [l for l,y in zip(layers,a_vals) if y is not None]
    ya = [y for y in a_vals if y is not None]
    if xa:
        ax.plot(xa, ya, color=COLORS['A'], linewidth=LW['A'],
                alpha=ALPHA['A'], zorder=3, solid_capstyle='round',
                label=LABELS['A'])
        ax.scatter([xa[-1]], [ya[-1]],
                   color=COLORS['A'], s=40, zorder=5, alpha=0.8)

    # Plot other conditions
    for cond in [c for c in conds if c != 'A']:
        yv = [profile[l].get(cond) for l in layers]
        xp = [l for l,y in zip(layers,yv) if y is not None]
        yp = [y for y in yv if y is not None]
        if not yp: continue
        ax.plot(xp, yp, color=COLORS[cond], linewidth=LW[cond],
                alpha=ALPHA[cond], zorder=4,
                solid_capstyle='round', label=LABELS[cond])
        ax.scatter([xp[-1]], [yp[-1]],
                   color=COLORS[cond], s=50, zorder=6)

    # Gap annotation at final layer
    p  = profile.get(final, {})
    c1, c2 = gap_info['pair']
    w1, w2 = p.get(c1), p.get(c2)
    if w1 is not None and w2 is not None:
        gap_val = gap_info['values'].get(model_name)
        if gap_val is None:
            gap_val = abs(w1 - w2)
        lo_w, hi_w = min(w1,w2), max(w1,w2)
        ax.annotate('', xy=(final, lo_w), xytext=(final, hi_w),
                    arrowprops=dict(arrowstyle='<->',
                                    color=TEXT_MAIN, lw=1.5))
        ax.text(final + len(layers)*0.012,
                (lo_w+hi_w)/2,
                gap_info['label'](gap_val),
                color=TEXT_MAIN, fontsize=8, fontweight='bold',
                ha='left', va='center',
                bbox=dict(boxstyle='round,pad=0.25',
                          facecolor='white',
                          edgecolor='#CCCCCC', alpha=0.9))

    ax.set_title(MLABEL[model_name], color=TEXT_MAIN,
                 fontsize=12, fontweight='bold', pad=8)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color('#DEE2E6')
        spine.set_linewidth(1.2)
    ax.set_xlabel('Layer', color=TEXT_MUTED,
                  fontsize=10, fontweight='bold')
    ax.set_ylabel('W → oracle', color=TEXT_MUTED,
                  fontsize=10, fontweight='bold')
    ax.set_ylim(bottom=0)

    # Zoom inset
    axins = inset_axes(ax, width="38%", height="42%",
                       loc='upper left',
                       bbox_to_anchor=(0.06, 0, 1, 1),
                       bbox_transform=ax.transAxes,
                       borderpad=0)
    axins.set_facecolor('#FFFFFF')
    axins.grid(True, color=GRID_COL, linewidth=0.5)
    zoom_layers = [l for l in layers if zoom_lo <= l <= zoom_hi+1]

    for cond in conds:
        yv = [profile[l].get(cond) for l in zoom_layers]
        xp = [l for l,y in zip(zoom_layers,yv) if y is not None]
        yp = [y for y in yv if y is not None]
        if not yp: continue
        axins.plot(xp, yp, color=COLORS[cond],
                   linewidth=LW[cond], alpha=ALPHA[cond])
        if xp:
            axins.scatter([xp[-1]], [yp[-1]],
                          color=COLORS[cond], s=30, zorder=5)

    if w1 is not None and w2 is not None:
        axins.annotate('', xy=(final, lo_w),
                       xytext=(final, hi_w),
                       arrowprops=dict(arrowstyle='<->',
                                       color=TEXT_MAIN, lw=1.5))
        # Y limits: show all conditions in zoom window
        zoom_vals = [
            profile[l].get(c)
            for l in zoom_layers for c in conds
            if profile[l].get(c) is not None
        ]
        if zoom_vals:
            pad = (max(zoom_vals) - min(zoom_vals)) * 0.1
            axins.set_ylim(min(zoom_vals)-pad, max(zoom_vals)+pad)

    axins.set_xlim(zoom_lo, zoom_hi+0.5)
    axins.tick_params(labelsize=7, colors=TEXT_MUTED)
    axins.set_title(f'L{zoom_lo}–L{zoom_hi}',
                    fontsize=7, color=TEXT_MUTED, pad=2)
    for spine in axins.spines.values():
        spine.set_color('#CCCCCC')
    mark_inset(ax, axins, loc1=2, loc2=3,
               fc="none", ec="#AAAAAA", alpha=0.4, ls='--')


def normalize_to_b(profile, b_profile):
    """
    Divide each condition's W at each layer by W(B_raw → oracle) at that layer.
    Removes the residual stream growth trend. Result = how much closer to oracle
    each condition is relative to objective baseline. Values < 1.0 mean closer
    to oracle than B.
    """
    norm = {}
    for layer in profile:
        if layer not in b_profile or b_profile[layer] == 0:
            continue
        norm[layer] = {}
        b_val = b_profile[layer]
        for cond, w in profile[layer].items():
            norm[layer][cond] = w / b_val
    return norm


def make_figure(story, conds, normalized=False, b_profiles=None):
    profiles = {m: load_profile(m) for m in MODELS}
    if normalized and b_profiles:
        profiles = {m: normalize_to_b(profiles[m], b_profiles[m])
                    for m in MODELS}

    fig = plt.figure(figsize=(16, 5.5), facecolor=BG,
                     layout='constrained')
    norm_note = '  (B-normalized: W÷W(B) per layer)' if normalized else ''
    fig.suptitle(TITLES[story] + norm_note, color=TEXT_MAIN,
                 fontsize=13, fontweight='bold')

    gs   = GridSpec(1, 4, figure=fig, width_ratios=[1,1,1,0.38])
    axes = [fig.add_subplot(gs[0,i]) for i in range(3)]

    for ax, model in zip(axes, MODELS):
        plot_panel(ax, profiles[model], model, conds, story)

    # Legend
    lax = fig.add_subplot(gs[0,3])
    lax.axis('off')
    y = 0.94
    for cond in conds:
        lax.plot([0,0.20],[y,y], color=COLORS[cond],
                 linewidth=LW[cond])
        lax.text(0.26, y, LABELS[cond],
                 color=TEXT_MAIN, fontsize=9, va='center')
        y -= 0.11
    y -= 0.04
    lax.plot([0,0.20],[y,y], color='#AAAAAA',
             linewidth=1.2, linestyle=':')
    lax.text(0.26, y, 'Oracle-proximity\nlayer',
             color=TEXT_MUTED, fontsize=9, va='center')
    y -= 0.22
    lax.text(0, y, LEGEND_NOTE[story],
             color=TEXT_MAIN, fontsize=9,
             bbox=dict(boxstyle='round,pad=0.4',
                       facecolor='#F8F9FA',
                       edgecolor='#DEE2E6'))

    suffix  = "_norm" if normalized else ""
    out_png = f"results/figures/fig_w_{story.lower()}{suffix}.png"
    out_pdf = f"results/figures/fig_w_{story.lower()}{suffix}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches='tight', facecolor=BG)
    fig.savefig(out_pdf, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    print(f"Saved: {out_png}")


def main():
    import psycopg2.extras
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tda.pipeline import (
        get_connection, get_primary_mask_id,
        load_tribe_vectors, build_oracle,
        load_model_vectors, get_model_info,
        reduce_for_ripser, compute_persistence,
        wasserstein_to_oracle,
    )

    print("Building oracle for normalization...")
    conn    = get_connection()
    cur     = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    mask_id = get_primary_mask_id(cur)
    tribe   = load_tribe_vectors(cur, mask_id, conditions=['A','B'])
    cur.close(); conn.close()
    _, oracle_dgm = build_oracle(tribe)

    b_profiles = {}
    for model_name in MODELS:
        print(f"  Loading B raw for {model_name}...")
        conn = get_connection()
        cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        info = get_model_info(cur, model_name)
        layer_vecs = load_model_vectors(cur, info["model_id"], conditions=['B'])
        cur.close(); conn.close()
        b_prof = {}
        for layer_idx in sorted(layer_vecs.keys()):
            if 'B' not in layer_vecs[layer_idx]:
                continue
            reduced = reduce_for_ripser(layer_vecs[layer_idx]['B'])
            diagram = compute_persistence(reduced)
            b_prof[layer_idx] = wasserstein_to_oracle(diagram, oracle_dgm)
        b_profiles[model_name] = b_prof

    # Absolute versions
    print("Generating absolute figures...")
    make_figure('ACD', ['A','C','D'])
    make_figure('ADG', ['A','D','G'])
    make_figure('ADE', ['A','D','E'])

    # B-normalized versions
    print("Generating normalized figures...")
    make_figure('ACD', ['A','C','D'], normalized=True, b_profiles=b_profiles)
    make_figure('ADG', ['A','D','G'], normalized=True, b_profiles=b_profiles)
    make_figure('ADE', ['A','D','E'], normalized=True, b_profiles=b_profiles)


if __name__ == "__main__":
    main()