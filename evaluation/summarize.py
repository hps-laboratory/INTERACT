"""Summary of the evaluated experiments -> outputs/results.json:
    python -m evaluation.summarize
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

from model.datasets import EXPERIMENTS, OUT_ROOT, experiment_groups, output_dir
from model.INTERACT import CHANNEL_LABELS, CH_NAMES, N_ELECTRODES
from evaluation.utils.connectivity import concentration, top_lower_triangle, mean_dict, ranked, stitch, top_cells, windows_concentration

THRESHOLDS = (0.01, 0.02, 0.05, 0.10)
FZCZ = ("Cz", "Fz")
# Experiments for which "Entire" (Section II-D3) is computed, and their models without positional encoding.
MAIN_EXPERIMENTS = {"cn": "cn_no_pe", "tsc": "tsc_no_pe", "hc": "hc_no_pe"}
WINDOWS_MS = [(-300 + 100 * w, -100 + 100 * w) for w in range(8)]


def czfz(pct: dict) -> float:
    return pct["Cz"] + pct["Fz"]


def load_fold(path: Path) -> dict:
    z = np.load(path)
    attn = z["attn"].astype(np.float64)
    sq, cnt = z["sq"], z["cnt"]
    pairs = [tuple(map(str, p)) for p in z["pairs"]]
    targets = [str(t) for t in z["targets"]]
    re = float(np.mean(sq.sum(axis=0) / cnt.sum(axis=0)))
    per_target = {}
    for i, t in enumerate(targets):
        rows = [j for j, p in enumerate(pairs) if p[1] == t]
        per_target[t] = {"attn": attn[i], "re": float(np.mean(sq[rows].sum(axis=0) / cnt[rows].sum(axis=0)))}
    return {"raw": attn.mean(axis=0), "re": re, "per_target": per_target, "gates": z["gates"].tolist()}


def summarize_group(folder: Path, with_targets: bool) -> tuple[dict, list[np.ndarray]] | tuple[None, None]:
    files = sorted((folder / "eval").glob("fold*.npz"), key=lambda p: int(p.stem[4:]))
    if not files:
        return None, None
    res, raws, per_subj = [], [], {}
    for f in files:
        d = load_fold(f)
        st = stitch(d["raw"])
        pooled, per_w = windows_concentration(st)
        thr = {z: windows_concentration(st, z)[0] for z in THRESHOLDS}
        res.append({"pct": pooled, "win": per_w, "thr": thr, "re": d["re"], "gates": d["gates"]})
        raws.append(d["raw"])
        if with_targets:
            for t, v in d["per_target"].items():
                per_subj.setdefault(t, []).append({"pct": windows_concentration(stitch(v["attn"]))[0], "re": v["re"]})
    pct = mean_dict([r["pct"] for r in res])
    win = [mean_dict([r["win"][w] for r in res]) for w in range(8)]
    out = {
        "n_models": len(res),
        "re_mean": statistics.mean(r["re"] for r in res),
        "re_sd": statistics.stdev([r["re"] for r in res]) if len(res) > 1 else 0.0,
        "re_per_model": {f.stem: r["re"] for f, r in zip(files, res)},
        "top3": ranked(pct, 3), "cz_fz": round(czfz(pct), 1),
        "top1_per_model": [max(r["pct"], key=r["pct"].get) for r in res],
        "thresholds": {f"{z:g}": {"top3": ranked(m := mean_dict([r["thr"][z] for r in res]), 3),
                                  "cz_fz": round(czfz(m), 1)} for z in THRESHOLDS},
        "time_windows": [{"window_ms": WINDOWS_MS[w], "top3": ranked(win[w], 3), "cz_fz": round(czfz(win[w]), 1)}
                         for w in range(8)],
        "gates": [r["gates"] for r in res],
    }
    if with_targets:
        out["subjects"] = {t: {"top3": ranked(m := mean_dict([v["pct"] for v in vals]), 3),
                               "cz": round(m["Cz"], 1), "fz": round(m["Fz"], 1), "cz_fz": czfz(m),
                               "re": statistics.mean(v["re"] for v in vals)} for t, vals in per_subj.items()}
    abl = sorted((folder / "ablation").glob("fold*.json"))
    if abl:
        src, n_sig, n_tested = Counter(), 0, 0
        for f in abl:
            for r in json.loads(f.read_text(encoding="utf-8"))["results"]:
                n_tested += 1
                if r["significant_fdr"]:
                    n_sig += 1
                    src[r["source"]] += 1
        out["ablation"] = {"n_significant": n_sig, "n_tested": n_tested, "top_sources": src.most_common(5)}
    return out, raws


def entire(raws: list[np.ndarray]) -> dict:
    st = stitch(np.mean(np.stack(raws), axis=0)).mean(axis=0)
    out = {}
    for z in THRESHOLDS:
        cells = top_cells(st, z)
        pct = concentration(cells)
        out[f"{z:g}"] = {"n_elements": len(cells), "top3": ranked(pct, 3), "cz_fz": round(czfz(pct), 1)}
    cells = top_cells(st, 0.01)
    out["elements_z1"] = [[CHANNEL_LABELS[r], CHANNEL_LABELS[c], round(float(st[r, c]), 3)] for r, c in cells]
    fz = [(r, c) for r, c in cells if CH_NAMES[r % N_ELECTRODES] in FZCZ]
    out["cz_fz_elements_z1"] = {"n": len(fz), "beta_band": sum(r // N_ELECTRODES == 2 for r, _ in fz),
                                "negative": sum(st[r, c] < 0 for r, c in fz)}
    return out


def positional_encoding_ablation(with_pe: dict, without_pe: dict) -> dict:
    out = {}
    for g in without_pe["groups"]:
        a, b = with_pe["groups"].get(g, {}).get("re_per_model", {}), without_pe["groups"][g]["re_per_model"]
        folds = sorted(set(a) & set(b))
        if folds:
            out[g] = {"n_models": len(folds),
                      "re_ratio": statistics.mean(b[f] for f in folds) / statistics.mean(a[f] for f in folds),
                      "n_models_with_increase": sum(b[f] > a[f] for f in folds)}
    return out


def gate_stats(groups: dict) -> dict:
    g = np.abs(np.array([x for v in groups.values() for x in v["gates"]]))
    return {k: [float(g[:, i].mean()), float(g[:, i].std(ddof=1))] for i, k in enumerate(("g_time", "g_space", "g_band"))}


def wpli_top(path: Path, n: int = 32) -> dict:
    w = top_lower_triangle(np.load(path)["wpli"], n)
    pairs = sorted(zip(*map(np.ndarray.tolist, np.nonzero(w))), key=lambda p: -w[p])
    ch = Counter(CH_NAMES[x % N_ELECTRODES] for p in pairs for x in set(p))
    bands = Counter("-".join(sorted({CHANNEL_LABELS[i].split("_")[0], CHANNEL_LABELS[j].split("_")[0]}))
                    for i, j in pairs)
    return {"pairs": [[CHANNEL_LABELS[i], CHANNEL_LABELS[j], round(float(w[i, j]), 3)] for i, j in pairs],
            "pairs_including_channel": ch.most_common(), "band_combinations": bands.most_common()}


def main() -> None:
    p = argparse.ArgumentParser(description="Summarize the evaluated experiments (all values reported in the paper).")
    p.add_argument("--out-root", default=str(OUT_ROOT))
    args = p.parse_args()
    root = Path(args.out_root)
    res: dict = {}

    for exp in EXPERIMENTS:
        groups, raws = {}, []
        all_groups = experiment_groups(exp)
        for g in all_groups:
            r, rw = summarize_group(output_dir(exp, g, root), with_targets=exp in MAIN_EXPERIMENTS)
            if r is not None:
                groups[g] = r
                raws += rw
        if not groups:
            continue
        res[exp] = {"groups": groups}
        if exp in MAIN_EXPERIMENTS and len(raws) == sum(len(v["folds"]) for v in all_groups.values()):
            res[exp]["entire"] = entire(raws)
            res[exp]["gates_abs_mean_sd"] = gate_stats(groups)

    for exp, no_pe in MAIN_EXPERIMENTS.items():
        if exp in res and no_pe in res:
            res[exp]["positional_encoding_ablation"] = positional_encoding_ablation(res[exp], res[no_pe])

    if "tsc" in res and "hc" in res:
        a = [v["cz_fz"] for g in res["tsc"]["groups"].values() for v in g["subjects"].values()]
        b = [v["cz_fz"] for g in res["hc"]["groups"].values() for v in g["subjects"].values()]
        u = mannwhitneyu(a, b, alternative="two-sided", method="exact")
        res["group_comparison"] = {
            "TSC_n": len(a), "HC_n": len(b),
            "TSC_median_IQR": [float(np.median(a)), float(np.percentile(a, 25)), float(np.percentile(a, 75))],
            "HC_median_IQR": [float(np.median(b)), float(np.percentile(b, 25)), float(np.percentile(b, 75))],
            "TSC_min": float(min(a)), "HC_max": float(max(b)),
            "U": float(u.statistic), "p_two_sided_exact": float(u.pvalue)}

    if "tsc_subject_reduction" in res and "tsc" in res:
        table = {"9": {g: v for g, v in res["tsc"]["groups"].items()}}
        for key, v in res["tsc_subject_reduction"]["groups"].items():
            g, n, s = key.split("_")
            table.setdefault(f"{n[1:]}_{s}", {})[g] = v
        res["subject_reduction_table"] = {
            k: {"cz_fz_mean": round(statistics.mean(v["cz_fz"] for v in gs.values()), 1),
                "top1": {g: v["top3"][0][0] for g, v in sorted(gs.items())},
                "re_mean": statistics.mean(v["re_mean"] for v in gs.values())} for k, gs in sorted(table.items())}

    for f in sorted((root / "wpli").glob("*.npz")):
        res.setdefault("wpli", {})[f.stem] = wpli_top(f)

    (root / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=_to_builtin), encoding="utf-8")
    _print(res)
    print(f"\nwrote {root / 'results.json'}")


def _to_builtin(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def _print(res: dict) -> None:
    for exp in res:
        if exp == "tsc_subject_reduction" or exp not in EXPERIMENTS:
            continue
        print(f"\n== {exp} ==")
        for g, v in res[exp]["groups"].items():
            line = f"  {g:>4}: RE {v['re_mean'] * 1e3:.2f} +/- {v['re_sd'] * 1e3:.2f} (x1e-3)  Cz+Fz {v['cz_fz']}%  top3 {v['top3']}"
            if "ablation" in v:
                a = v["ablation"]
                line += f"\n        ablation: {a['n_significant']}/{a['n_tested']} significant, top sources {a['top_sources'][:3]}"
            print(line)
        if "entire" in res[exp]:
            e = res[exp]["entire"]["0.01"]
            print(f"  Entire (z=1%): top3 {e['top3']}, Cz+Fz {e['cz_fz']}%")
            print(f"  |gates| mean, SD over models: {res[exp]['gates_abs_mean_sd']}")
        for g, v in res[exp].get("positional_encoding_ablation", {}).items():
            print(f"  without positional encoding ({g}): RE x{v['re_ratio']:.2f}, "
                  f"increased in {v['n_models_with_increase']}/{v['n_models']} models")
    if "group_comparison" in res:
        print(f"\n== group comparison (Cz+Fz per test subject) ==\n  {res['group_comparison']}")
    if "subject_reduction_table" in res:
        print("\n== subject reduction (TSC) ==")
        for k, v in res["subject_reduction_table"].items():
            print(f"  {k}: Cz+Fz {v['cz_fz_mean']}%  top1 {v['top1']}  RE {v['re_mean'] * 1e3:.2f}e-3")
    for g, v in res.get("wpli", {}).items():
        print(f"\n== wPLI top 32 ({g}) ==\n  bands {v['band_combinations']}\n  channels {v['pairs_including_channel'][:5]}")


if __name__ == "__main__":
    main()
