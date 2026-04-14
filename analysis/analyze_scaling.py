import os
#!/usr/bin/env python3
"""
analyze_scaling.py
Cross-model scaling analysis for the TRIBE topology study.

Pulls Wasserstein distance profiles for all 3 conditions across all 3 model sizes
and produces a comprehensive figure with 6 panels:

  1. W profiles for all 3 conditions — 8B
  2. W profiles for all 3 conditions — 70B
  3. W profiles for all 3 conditions — 405B
  4. Condition B trajectory across all 3 models (the "dip" analysis)
  5. Best-layer W minimum per condition per model (scaling law)
  6. Introspective amplification ratio per model (C<A % of layers)

Usage:
    python3 analyze_scaling.py
    python3 analyze_scaling.py --output /path/to/output.png
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import psycopg2

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

DB_CONFIG = {
    "host":     "localhost",
    "port":     5432,
    "dbname":   os.getenv("DB_NAME", "self_reference_geometry"),
    "user":     os.getenv("DB_USER", ""),
    "password": os.getenv("DB_PASSWORD", ""),
}

MODELS = [
    ("llama-3-8b",   32,  "#4C9BE8"),   # blue
    ("llama-3-70b",  80,  "#9B59B6"),   # purple
    ("llama-3-405b", 126, "#E84C4C"),   # red
]

COND_COLORS = {
    "A": "#2196F3",   # blue  — human self-ref
    "B": "#9E9E9E",   # grey  — objective
    "C": "#E91E63",   # pink  — model self-ref
}

COND_LABELS = {
    "A": "Condition A — Human Self-Ref",
    "B": "Condition B — Objective Baseline",
    "C": "Condition C — Model Self-Ref",
}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_wasserstein_profile(cur, model_name: str) -> dict:
    """
    Returns {condition: np.ndarray(n_layers)} of mean Wasserstein distances.
    Pulls from tda_results table.
    """
    cur.execute("""
        SELECT tr.layer_index, ts.condition, tr.wasserstein_to_oracle
        FROM tda_results tr
        JOIN llama_activations la ON tr.activation_id = la.activation_id
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        JOIN model_registry mr ON la.model_id = mr.model_id
        WHERE mr.model_name = %s
          AND tr.wasserstein_to_oracle IS NOT NULL
        ORDER BY tr.layer_index, ts.condition
    """, (model_name,))
    rows = cur.fetchall()

    if not rows:
        log.warning(f"No tda_results found for {model_name} — falling back to llama_activations stats")
        return load_wasserstein_from_activations(cur, model_name)

    from collections import defaultdict
    data = defaultdict(lambda: defaultdict(list))
    for layer_idx, condition, w in rows:
        data[condition][layer_idx].append(w)

    result = {}
    for cond, layers in data.items():
        n_layers = max(layers.keys()) + 1
        profile = np.zeros(n_layers)
        for layer_idx, vals in layers.items():
            profile[layer_idx] = np.mean(vals)
        result[cond] = profile

    return result


def load_wasserstein_from_activations(cur, model_name: str) -> dict:
    """
    Fallback: reconstruct approximate W profile from full_dim_norm per condition.
    Used if tda_results table is not populated.
    """
    cur.execute("""
        SELECT la.layer_index, ts.condition,
               AVG(la.full_dim_norm) as mean_norm,
               STDDEV(la.full_dim_norm) as std_norm
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        JOIN model_registry mr ON la.model_id = mr.model_id
        WHERE mr.model_name = %s
        GROUP BY la.layer_index, ts.condition
        ORDER BY la.layer_index, ts.condition
    """, (model_name,))
    rows = cur.fetchall()

    from collections import defaultdict
    data = defaultdict(dict)
    for layer_idx, condition, mean_norm, std_norm in rows:
        data[condition][layer_idx] = float(mean_norm) if mean_norm else 0.0

    result = {}
    for cond, layers in data.items():
        n_layers = max(layers.keys()) + 1
        profile = np.array([layers.get(i, 0.0) for i in range(n_layers)])
        result[cond] = profile

    return result


def load_tda_summary(cur, model_name: str) -> dict:
    """
    Load per-layer W distances from layer_comparison table.
    """
    cur.execute("""
        SELECT lc.layer_index,
               lc.wasserstein_a_vs_tribe,
               lc.wasserstein_b_vs_tribe,
               lc.wasserstein_c_vs_tribe,
               lc.normalized_depth
        FROM layer_comparison lc
        JOIN model_registry mr ON lc.model_id = mr.model_id
        WHERE mr.model_name = %s
        ORDER BY lc.layer_index
    """, (model_name,))
    rows = cur.fetchall()

    if not rows:
        log.warning(f"  No layer_comparison rows for {model_name}")
        return None

    layers = np.array([r[0] for r in rows])
    w_a    = np.array([float(r[1]) if r[1] is not None else np.nan for r in rows])
    w_b    = np.array([float(r[2]) if r[2] is not None else np.nan for r in rows])
    w_c    = np.array([float(r[3]) if r[3] is not None else np.nan for r in rows])
    norm   = np.array([float(r[4]) if r[4] is not None else np.nan for r in rows])

    log.info(f"  layer_comparison: {len(layers)} layers loaded")
    return {"A": w_a, "B": w_b, "C": w_c, "layers": layers, "norm": norm}


def _pivot_tda_rows(rows):
    from collections import defaultdict
    data = defaultdict(lambda: defaultdict(list))
    for layer_idx, condition, w in rows:
        if w is not None:
            data[condition][layer_idx].append(float(w))

    if not data:
        return None

    all_layers = sorted({l for cond_data in data.values() for l in cond_data.keys()})
    layers = np.array(all_layers)
    result = {"layers": layers}
    for cond in ["A", "B", "C"]:
        if cond in data:
            result[cond] = np.array([
                np.mean(data[cond].get(l, [np.nan])) for l in all_layers
            ])
        else:
            result[cond] = np.full(len(layers), np.nan)
    return result


def load_activation_norms(cur, model_name: str) -> dict:
    """
    Load per-layer mean activation norm per condition.
    Used as supplementary data.
    """
    cur.execute("""
        SELECT la.layer_index, ts.condition,
               AVG(la.full_dim_norm) as mean_norm
        FROM llama_activations la
        JOIN tribe_stimuli ts ON la.stimulus_id = ts.stimulus_id
        JOIN model_registry mr ON la.model_id = mr.model_id
        WHERE mr.model_name = %s
        GROUP BY la.layer_index, ts.condition
        ORDER BY la.layer_index, ts.condition
    """, (model_name,))
    rows = cur.fetchall()

    from collections import defaultdict
    data = defaultdict(dict)
    for layer_idx, condition, mean_norm in rows:
        data[condition][layer_idx] = float(mean_norm) if mean_norm else 0.0

    result = {}
    for cond in ["A", "B", "C"]:
        if cond in data:
            n_layers = max(data[cond].keys()) + 1
            result[cond] = np.array([data[cond].get(i, 0.0) for i in range(n_layers)])
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Analysis helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_amplification_ratio(w_a, w_c):
    """Fraction of layers where C < A (introspective amplification)."""
    valid = ~(np.isnan(w_a) | np.isnan(w_c))
    if valid.sum() == 0:
        return 0.0
    return (w_c[valid] < w_a[valid]).sum() / valid.sum()


def find_best_layer(w, layers=None):
    """Index and value of minimum W distance."""
    if layers is None:
        layers = np.arange(len(w))
    valid = ~np.isnan(w)
    if not valid.any():
        return None, np.nan
    idx = np.nanargmin(w)
    return layers[idx], w[idx]


def normalize_layer_depth(w, n_layers):
    """Normalize layer index to [0, 1] for cross-model comparison."""
    return np.linspace(0, 1, n_layers)


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_scaling_analysis(all_data: dict, output_path: str):
    fig = plt.figure(figsize=(20, 24))
    fig.patch.set_facecolor("#0F0F0F")

    gs = gridspec.GridSpec(4, 3, figure=fig,
                           hspace=0.45, wspace=0.35,
                           top=0.93, bottom=0.05,
                           left=0.07, right=0.97)

    ax_style = dict(facecolor="#1A1A1A",
                    tick_params=dict(colors="#AAAAAA", labelsize=8),
                    spine_color="#333333")

    def style_ax(ax, title, xlabel, ylabel):
        ax.set_facecolor(ax_style["facecolor"])
        ax.set_title(title, color="#FFFFFF", fontsize=10, pad=6, fontweight="bold")
        ax.set_xlabel(xlabel, color="#AAAAAA", fontsize=8)
        ax.set_ylabel(ylabel, color="#AAAAAA", fontsize=8)
        ax.tick_params(colors="#AAAAAA", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#333333")
        ax.grid(True, alpha=0.15, color="#FFFFFF", linewidth=0.5)

    # ── Row 0: Per-model W profiles ───────────────────────────────────────────
    for col, (model_name, n_layers, model_color) in enumerate(MODELS):
        ax = fig.add_subplot(gs[0, col])
        data = all_data.get(model_name)

        if data is None:
            ax.text(0.5, 0.5, f"No data\n{model_name}",
                    ha="center", va="center", color="#FF4444",
                    transform=ax.transAxes)
            style_ax(ax, model_name, "Layer", "W→oracle")
            continue

        layers = data["layers"]
        for cond in ["A", "B", "C"]:
            w = data.get(cond)
            if w is None:
                continue
            ax.plot(layers, w,
                    color=COND_COLORS[cond],
                    linewidth=1.5,
                    label=f"Cond {cond}",
                    alpha=0.9)

        # Shade introspective amplification
        w_a = data.get("A")
        w_c = data.get("C")
        if w_a is not None and w_c is not None:
            amp_mask = w_c < w_a
            ax.fill_between(layers, w_a, w_c,
                            where=amp_mask,
                            alpha=0.15, color="#E91E63",
                            label="Introspective amp.")

        # Mark best layers
        best_l_a, best_w_a = find_best_layer(w_a, layers)
        best_l_c, best_w_c = find_best_layer(w_c, layers)
        if best_l_a is not None:
            ax.axvline(best_l_a, color=COND_COLORS["A"],
                       linestyle="--", alpha=0.5, linewidth=1)
            ax.annotate(f"L{best_l_a}\nW={best_w_a:.2f}",
                        xy=(best_l_a, best_w_a),
                        xytext=(best_l_a + n_layers * 0.05, best_w_a + 50),
                        color=COND_COLORS["A"], fontsize=7,
                        arrowprops=dict(arrowstyle="->", color=COND_COLORS["A"], lw=0.8))

        model_label = model_name.replace("llama-3-", "LLaMA-3 ").upper()
        style_ax(ax, f"{model_label} — W Distance Profile",
                 "Layer Index", "Wasserstein Distance to Oracle")
        ax.legend(fontsize=7, framealpha=0.3,
                  labelcolor="white", facecolor="#1A1A1A",
                  edgecolor="#333333")

    # ── Row 1: Condition B dip analysis across all models ─────────────────────
    ax_b = fig.add_subplot(gs[1, :])
    style_ax(ax_b,
             "Condition B (Objective Baseline) — W Distance Profile Across Model Sizes\n"
             "Does the model check and reject the object's relationship to self-reference?",
             "Normalized Layer Depth (0=input, 1=output)",
             "Wasserstein Distance to Oracle")

    for model_name, n_layers, model_color in MODELS:
        data = all_data.get(model_name)
        if data is None:
            continue
        w_b = data.get("B")
        if w_b is None:
            continue
        layers_norm = normalize_layer_depth(w_b, len(w_b))
        label = model_name.replace("llama-3-", "LLaMA-3 ").upper()
        ax_b.plot(layers_norm, w_b,
                  color=model_color,
                  linewidth=2.0,
                  label=label,
                  alpha=0.9)

        # Mark minimum of B
        best_idx = np.nanargmin(w_b)
        best_norm = layers_norm[best_idx]
        ax_b.scatter([best_norm], [w_b[best_idx]],
                     color=model_color, s=60, zorder=5,
                     marker="v")
        ax_b.annotate(f"min W={w_b[best_idx]:.1f}\n@{best_norm:.2f}",
                      xy=(best_norm, w_b[best_idx]),
                      xytext=(best_norm + 0.03, w_b[best_idx] + 30),
                      color=model_color, fontsize=7,
                      arrowprops=dict(arrowstyle="->", color=model_color, lw=0.8))

    ax_b.legend(fontsize=9, framealpha=0.3,
                labelcolor="white", facecolor="#1A1A1A",
                edgecolor="#333333")
    ax_b.axvspan(0.08, 0.18, alpha=0.08, color="#FFFF00",
                 label="Early layer window")

    # ── Row 2: Normalized profiles — all conditions all models overlay ────────
    ax_norm_a = fig.add_subplot(gs[2, 0])
    ax_norm_b = fig.add_subplot(gs[2, 1])
    ax_norm_c = fig.add_subplot(gs[2, 2])

    # Compute shared y-axis max across all conditions and models
    shared_y_max = 0
    for cond in ["A", "B", "C"]:
        for model_name, _, _ in MODELS:
            data = all_data.get(model_name)
            if data is None:
                continue
            w = data.get(cond)
            if w is not None:
                valid = w[~np.isnan(w)]
                if len(valid) > 0:
                    shared_y_max = max(shared_y_max, float(np.max(valid)))
    shared_y_max *= 1.05  # 5% headroom

    for cond, ax_norm in [("A", ax_norm_a), ("B", ax_norm_b), ("C", ax_norm_c)]:
        cond_label = COND_LABELS[cond]
        style_ax(ax_norm,
                 f"{cond_label}\nNormalized W Profile Across Model Sizes",
                 "Normalized Layer Depth",
                 "Wasserstein Distance to Oracle")

        for model_name, n_layers, model_color in MODELS:
            data = all_data.get(model_name)
            if data is None:
                continue
            w = data.get(cond)
            if w is None:
                continue
            layers_norm = normalize_layer_depth(w, len(w))
            label = model_name.replace("llama-3-", "").upper()
            ax_norm.plot(layers_norm, w,
                         color=model_color,
                         linewidth=1.8,
                         label=label,
                         alpha=0.85)

        ax_norm.set_ylim(0, shared_y_max)
        ax_norm.legend(fontsize=7, framealpha=0.3,
                       labelcolor="white", facecolor="#1A1A1A",
                       edgecolor="#333333")

    # ── Row 3: Scaling law summary ────────────────────────────────────────────
    ax_min  = fig.add_subplot(gs[3, 0])
    ax_amp  = fig.add_subplot(gs[3, 1])
    ax_gap  = fig.add_subplot(gs[3, 2])

    model_names   = [m[0].replace("llama-3-", "") for m in MODELS]
    model_colors  = [m[2] for m in MODELS]
    model_sizes   = [8, 70, 405]  # B params

    min_w_a = []
    min_w_c = []
    min_w_b = []
    amp_ratios = []
    best_layer_norm_a = []
    best_layer_norm_c = []
    c_minus_a_at_best = []

    for model_name, n_layers, _ in MODELS:
        data = all_data.get(model_name)
        if data is None:
            min_w_a.append(np.nan)
            min_w_c.append(np.nan)
            min_w_b.append(np.nan)
            amp_ratios.append(np.nan)
            best_layer_norm_a.append(np.nan)
            best_layer_norm_c.append(np.nan)
            c_minus_a_at_best.append(np.nan)
            continue

        w_a = data.get("A", np.full(n_layers, np.nan))
        w_b = data.get("B", np.full(n_layers, np.nan))
        w_c = data.get("C", np.full(n_layers, np.nan))
        layers = data["layers"]

        best_l_a, best_a = find_best_layer(w_a, layers)
        best_l_c, best_c = find_best_layer(w_c, layers)
        best_l_b, best_b = find_best_layer(w_b, layers)

        min_w_a.append(best_a)
        min_w_c.append(best_c)
        min_w_b.append(best_b)
        amp_ratios.append(compute_amplification_ratio(w_a, w_c) * 100)

        if best_l_a is not None:
            best_layer_norm_a.append(best_l_a / n_layers)
        else:
            best_layer_norm_a.append(np.nan)

        if best_l_c is not None:
            best_layer_norm_c.append(best_l_c / n_layers)
        else:
            best_layer_norm_c.append(np.nan)

        # Gap between C and A at their shared best layer (use A's best layer)
        if best_l_a is not None:
            best_l_a_idx = np.where(layers == best_l_a)[0]
            if len(best_l_a_idx) > 0:
                idx = best_l_a_idx[0]
                c_minus_a_at_best.append(float(w_c[idx]) - float(w_a[idx]))
            else:
                c_minus_a_at_best.append(np.nan)
        else:
            c_minus_a_at_best.append(np.nan)

    x = np.arange(len(MODELS))
    bar_w = 0.28

    # Panel 1: Min W per condition per model
    style_ax(ax_min,
             "Minimum W Distance to Oracle\nby Condition and Model Size",
             "Model Size", "Min Wasserstein Distance")
    bars_a = ax_min.bar(x - bar_w, min_w_a, bar_w,
                         label="Cond A", color=COND_COLORS["A"], alpha=0.85)
    bars_b = ax_min.bar(x,          min_w_b, bar_w,
                         label="Cond B", color=COND_COLORS["B"], alpha=0.85)
    bars_c = ax_min.bar(x + bar_w, min_w_c, bar_w,
                         label="Cond C", color=COND_COLORS["C"], alpha=0.85)
    ax_min.set_xticks(x)
    ax_min.set_xticklabels([f"{s}B" for s in model_sizes], color="#AAAAAA")
    ax_min.legend(fontsize=8, framealpha=0.3,
                  labelcolor="white", facecolor="#1A1A1A",
                  edgecolor="#333333")
    for bars in [bars_a, bars_b, bars_c]:
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax_min.text(bar.get_x() + bar.get_width()/2, h + 0.05,
                            f"{h:.2f}", ha="center", va="bottom",
                            color="#FFFFFF", fontsize=6)

    # Panel 2: Introspective amplification ratio
    style_ax(ax_amp,
             "Introspective Amplification\n% of Layers Where C < A",
             "Model Size", "% Layers (C < A)")
    bars_amp = ax_amp.bar(x, amp_ratios, 0.5,
                           color=model_colors, alpha=0.85)
    ax_amp.set_xticks(x)
    ax_amp.set_xticklabels([f"{s}B" for s in model_sizes], color="#AAAAAA")
    ax_amp.set_ylim(0, 105)
    ax_amp.axhline(100, color="#FFFFFF", linestyle="--", alpha=0.3, linewidth=1)
    for bar, val in zip(bars_amp, amp_ratios):
        if not np.isnan(val):
            ax_amp.text(bar.get_x() + bar.get_width()/2, val + 0.5,
                        f"{val:.1f}%", ha="center", va="bottom",
                        color="#FFFFFF", fontsize=9, fontweight="bold")

    # Panel 3: C-A gap at A's best layer (how much more amplified is C vs A at peak)
    style_ax(ax_gap,
             "C − A Gap at A's Best Layer\n(Amplification magnitude at oracle proximity peak)",
             "Model Size", "W(C) − W(A) at best-A layer")
    bars_gap = ax_gap.bar(x, c_minus_a_at_best, 0.5,
                           color=model_colors, alpha=0.85)
    ax_gap.set_xticks(x)
    ax_gap.set_xticklabels([f"{s}B" for s in model_sizes], color="#AAAAAA")
    ax_gap.axhline(0, color="#FFFFFF", linestyle="--", alpha=0.3, linewidth=1)
    for bar, val in zip(bars_gap, c_minus_a_at_best):
        if not np.isnan(val):
            ax_gap.text(bar.get_x() + bar.get_width()/2,
                        val + (0.02 if val >= 0 else -0.5),
                        f"{val:.2f}", ha="center", va="bottom",
                        color="#FFFFFF", fontsize=9, fontweight="bold")

    # Title
    fig.suptitle(
        "TRIBE Topology Study — Cross-Model Scaling Analysis\n"
        "LLaMA-3 8B / 70B / 405B — Self-Reference Geometry vs DMN Oracle",
        color="#FFFFFF", fontsize=13, fontweight="bold", y=0.97
    )

    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    log.info(f"  Saved: {output_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Cross-model scaling analysis")
    parser.add_argument("--output", default="/home/daedalus2025/Regulus/research/tribe_topology_study/outputs/scaling_analysis.png")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("TRIBE Topology Study — Cross-Model Scaling Analysis")
    log.info("=" * 60)

    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur  = conn.cursor()
        log.info("  ✓ Connected to DB")
    except Exception as e:
        log.error(f"  ✗ DB connection failed: {e}")
        sys.exit(1)

    all_data = {}
    for model_name, n_layers, color in MODELS:
        log.info(f"\n  Loading {model_name} ...")
        data = load_tda_summary(cur, model_name)
        if data is not None:
            log.info(f"    ✓ Loaded TDA data: {len(data['layers'])} layers")
            for cond in ["A", "B", "C"]:
                w = data.get(cond)
                if w is not None:
                    best_l, best_w = find_best_layer(w, data["layers"])
                    amp = compute_amplification_ratio(
                        data.get("A", np.full(len(w), np.nan)), w
                    ) if cond == "C" else None
                    log.info(f"    Cond {cond}: min W={best_w:.4f} at L{best_l}" +
                             (f"  amp={amp*100:.1f}%" if amp is not None else ""))
        else:
            log.warning(f"    No TDA data — using activation norms as proxy")
            data = {"layers": np.arange(n_layers)}
            norms = load_activation_norms(cur, model_name)
            data.update(norms)
        all_data[model_name] = data

    cur.close()
    conn.close()

    log.info(f"\n  Generating figure ...")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plot_scaling_analysis(all_data, args.output)

    log.info("\n  ✓ Done")
    log.info(f"  Output: {args.output}")


if __name__ == "__main__":
    main()