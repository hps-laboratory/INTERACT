"""Fig. 2: attention-derived connectivity and wPLI:
    python -m evaluation.make_figures --experiments cn
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"
import matplotlib.pyplot as plt
import numpy as np

from model.datasets import EXPERIMENTS, OUT_ROOT, experiment_groups, output_dir
from evaluation.utils.connectivity import keep_top_percent_abs, stitch, top_lower_triangle
from evaluation.utils.plotting import draw_connectivity_diagram, draw_heatmap

def pooled_attention(experiment: str, root: Path, allow_partial: bool = False) -> np.ndarray:
    raws, groups = [], experiment_groups(experiment)
    for g in groups:
        for f in sorted((output_dir(experiment, g, root) / "eval").glob("fold*.npz")):
            raws.append(np.load(f)["attn"].astype(np.float64).mean(axis=0))
    n_models = sum(len(v["folds"]) for v in groups.values())
    if not raws or (len(raws) != n_models and not allow_partial):
        raise SystemExit(f"{experiment}: expected {n_models} evaluated models, found {len(raws)}")
    return keep_top_percent_abs(stitch(np.mean(np.stack(raws), axis=0)).mean(axis=0), 0.01)


def make(name: str, title: str, mats: dict, cmap: str, xlabel: str, ylabel: str, cbar: str, directed: bool,
         out_dir: Path) -> None:
    fig, axes = plt.subplots(len(mats), 2, figsize=(7.16, 3.7 * len(mats)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.25, 0.75]})
    for i, (label, w) in enumerate(mats.items()):
        draw_heatmap(axes[i, 0], w, cmap, xlabel, ylabel, cbar)
        draw_connectivity_diagram(axes[i, 1], w, directed=directed)
        axes[i, 0].annotate(label, xy=(-0.26, 0.5), xycoords="axes fraction", fontsize=11, fontweight="bold",
                            rotation=90, ha="center", va="center")
    axes[0, 0].set_title(title, fontsize=10, pad=30)
    fig.tight_layout(w_pad=1.0, h_pad=1.5)
    for ext in ("png", "eps"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=600 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir / name}.png/.eps")


def main() -> None:
    p = argparse.ArgumentParser(description="Fig. 2: attention-derived connectivity and wPLI.")
    p.add_argument("--experiments", nargs="*", default=["cn"], help="one row per experiment (paper: tsc hc)")
    p.add_argument("--out-root", default=str(OUT_ROOT))
    p.add_argument("--allow-partial", action="store_true", help="use the evaluated models even if some are missing (tests)")
    args = p.parse_args()
    root = Path(args.out_root)
    out_dir = root / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = {e: EXPERIMENTS[e]["data"] for e in args.experiments}
    make("fig2a_attention", "Attention-derived connectivity (INTERACT)",
         {groups[e]: pooled_attention(e, root, args.allow_partial) for e in groups}, "Reds", "Source EEG", "Target EEG",
         "|standardized weight|", True, out_dir)
    make("fig2b_wpli", "wPLI",
         {g: top_lower_triangle(np.load(root / "wpli" / f"{g}.npz")["wpli"]) for g in groups.values()}, "Blues",
         "EEG signal", "EEG signal", "wPLI", False, out_dir)


if __name__ == "__main__":
    main()
