"""
Generates the 4-panel benchmark comparison chart:
Throughput / p50 Latency / p95 Latency / Token throughput
across Light / Medium / Heavy load for all systems.
Matches and exceeds Meghashyam's chart style.
Run: python report/generate_load_chart.py
"""

from pathlib import Path
import json
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

RESULTS_DIR = Path("results")
REPORT_DIR  = Path("report")
REPORT_DIR.mkdir(exist_ok=True)

SYSTEMS = ["Baseline", "NF4 Quantized", "Speculative Decoding (K=5)", "Continuous Batching (vLLM)"]
LOADS   = ["light", "medium", "heavy"]
COLORS  = ["#888780", "#4BC0C0", "#9966FF", "#36A2EB"]
HATCHES = ["", "//", "..", "xx"]
LABELS  = ["Baseline", "NF4 4-bit", "Spec Decode K=5", "Cont. Batching"]


def load_data() -> dict:
    files = sorted(RESULTS_DIR.glob("load_test_comparison_*.json"))
    if not files:
        raise FileNotFoundError("No load test results found. Run scripts/load_test_comparison.py first.")
    with open(files[-1]) as f:
        return json.load(f)


def grouped_bars(ax, values_by_system, title, ylabel, load_labels, colors, hatches, system_labels,
                 invert=False):
    n_systems = len(system_labels)
    n_loads   = len(load_labels)
    x = np.arange(n_loads)
    width = 0.18
    offsets = np.linspace(-(n_systems-1)/2, (n_systems-1)/2, n_systems) * width

    for i, (vals, color, hatch, label) in enumerate(zip(values_by_system, colors, hatches, system_labels)):
        bars = ax.bar(
            x + offsets[i], vals, width,
            label=label,
            color=color,
            hatch=hatch,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.92,
        )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_ylabel(ylabel, fontsize=9, color="#555")
    ax.set_xticks(x)
    ax.set_xticklabels([l.capitalize() for l in load_labels], fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--", linewidth=0.7)
    ax.tick_params(axis="y", labelsize=8)

    if invert:
        ax.invert_yaxis()


def main():
    data = load_data()
    systems_data = data["systems"]

    # Extract per-metric per-load values
    req_s     = [[systems_data.get(s, {}).get(l, {}).get("throughput_req_s",   0) for l in LOADS] for s in SYSTEMS]
    p50_ms    = [[systems_data.get(s, {}).get(l, {}).get("p50_latency_ms",     0) for l in LOADS] for s in SYSTEMS]
    p95_ms    = [[systems_data.get(s, {}).get(l, {}).get("p95_latency_ms",     0) for l in LOADS] for s in SYSTEMS]
    tokens_s  = [[systems_data.get(s, {}).get(l, {}).get("throughput_tokens_s",0) for l in LOADS] for s in SYSTEMS]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "LLM Inference Optimization — Multiple loads (light / medium / heavy)\n"
        f"Model: {data['model']} | max_new_tokens={data['max_new_tokens']}",
        fontsize=12, fontweight="bold", y=1.01
    )

    grouped_bars(axes[0,0], req_s,    "Throughput",      "Requests / sec",      LOADS, COLORS, HATCHES, LABELS)
    grouped_bars(axes[0,1], p50_ms,   "p50 Latency",     "Milliseconds",        LOADS, COLORS, HATCHES, LABELS)
    grouped_bars(axes[1,0], p95_ms,   "p95 Latency",     "Milliseconds",        LOADS, COLORS, HATCHES, LABELS)
    grouped_bars(axes[1,1], tokens_s, "Token Throughput", "Tokens / sec",       LOADS, COLORS, HATCHES, LABELS)

    # Unified legend below charts
    handles = [
        plt.Rectangle((0,0),1,1, color=c, hatch=h, edgecolor="white", alpha=0.92)
        for c, h in zip(COLORS, HATCHES)
    ]
    fig.legend(
        handles, LABELS,
        loc="lower center", ncol=4,
        fontsize=9, frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])

    out = REPORT_DIR / "load_comparison_4panel.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
