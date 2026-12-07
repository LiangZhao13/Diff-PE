"""Stage 2 Suite A Supplement: 5-Seed Robustness & Paired Statistical Differences.

Evaluates prior, SAGA/GA, Pure PINN, Unregularized AD-PE, and Diff-PE across 5 varied
trials changing measurement SNR (15-20 dB), complex array calibration bias (3-7%),
two-sided initializations (above and below ground truth), and RNG seeds.
Reuses verified canonical seed=2026 results directly from results/stage2/synth_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from diff_pe.benchmarks.synthetic_env import (
    MULTISEED_CONFIGS,
    build_multiseed_synthetic_trial,
    compute_reference_clean_pressures,
    generate_synthetic_slope_front_benchmark,
)
from diff_pe.solver import WaveguideGrid
from experiments.run_synthetic_stage2 import (
    run_ad_pe_method,
    run_diff_pe_method,
    run_gp_bo_method,
    run_pinn_method,
    run_prior_method,
    run_saga_method,
    run_turbo_method,
)

SEEDS = [2026, 2027, 2028, 2029, 2030]
METHODS = ["prior", "saga_ga", "gp_bo", "turbo", "pinn", "ad_pe", "diff_pe"]
BASELINES = ["prior", "saga_ga", "gp_bo", "turbo", "pinn", "ad_pe"]

METRIC_SPECS = [
    ("ssp_2d_rmse_ms", "lower"),
    ("ssp_front_rmse_ms", "lower"),
    ("ssp_mean_profile_rmse_ms", "lower"),
    ("tl_2d_rmse_db", "lower"),
    ("bartlett_train", "higher"),
    ("bartlett_lfo", "higher"),
    ("bartlett_lro", "higher"),
    ("h_sed_err_m", "lower"),
    ("c_sed_top_err_ms", "lower"),
    ("rho_sed_err", "lower"),
    ("alpha_sed_err", "lower"),
    ("vla_tilt_err_deg", "lower"),
    ("tla_tilt_err_deg", "lower"),
    ("hamilton_residual", "lower"),
    ("pde_residual_rms", "lower"),
    ("pde_residual_rel", "lower"),
]


def _strip_heavy_fields(entry: Dict[str, object]) -> Dict[str, object]:
    """Remove large 2D float matrices so multi-seed JSON remains concise."""
    out = dict(entry)
    out.pop("ssp_anom_2d", None)
    if "uq" in out and isinstance(out["uq"], dict):
        uq_copy = dict(out["uq"])
        uq_copy.pop("ssp_2d_std", None)
        out["uq"] = uq_copy
    return out


def _vec_stats(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "values": [float(v) for v in arr],
    }


def _paired_stats(ours: List[float], base: List[float], direction: str) -> Dict[str, object]:
    a = np.asarray(ours, dtype=np.float64)
    b = np.asarray(base, dtype=np.float64)
    d = a - b  # Diff-PE minus Baseline
    q25, med, q75 = np.percentile(d, [25.0, 50.0, 75.0])
    wins = int(np.sum(d < 0.0)) if direction == "lower" else int(np.sum(d > 0.0))
    ties = int(np.sum(np.isclose(d, 0.0, atol=1e-12)))

    if np.all(np.isclose(d, 0.0, atol=1e-12)) or np.std(d, ddof=1) < 1e-12:
        t_p = 1.0
        w_p = 1.0
    else:
        _, t_pval = stats.ttest_rel(a, b)
        t_p = float(t_pval) if np.isfinite(t_pval) else 1.0
        try:
            _, w_pval = stats.wilcoxon(d, zero_method="wilcox")
            w_p = float(w_pval) if np.isfinite(w_pval) else 1.0
        except ValueError:
            w_p = 1.0

    return {
        "direction": direction,
        "n_trials": int(len(d)),
        "diff_pe_mean": float(np.mean(a)),
        "baseline_mean": float(np.mean(b)),
        "mean_diff": float(np.mean(d)),
        "std_diff": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
        "median_diff": float(med),
        "q25_diff": float(q25),
        "q75_diff": float(q75),
        "iqr_diff": float(q75 - q25),
        "wins": wins,
        "ties": ties,
        "losses": int(len(d) - wins - ties),
        "paired_t_p": t_p,
        "wilcoxon_p": w_p,
        "per_seed_diffs": [float(v) for v in d],
    }


def generate_multiseed_figure(summary: Dict[str, object], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
    all_specs = [
        ("prior", "Prior", "#9e9e9e"),
        ("saga_ga", "SAGA/GA", "#ff7f0e"),
        ("gp_bo", "GP-BO+PE", "#17becf"),
        ("turbo", "TuRBO+PE", "#2ca02c"),
        ("pinn", "Pure PINN", "#9467bd"),
        ("ad_pe", "AD-PE", "#d62728"),
        ("diff_pe", "Diff-PE\n(Ours)", "#1f77b4"),
    ]
    present = [(k, lbl, col) for k, lbl, col in all_specs if k in summary["per_method"]]
    p_methods = [k for k, _, _ in present]
    m_labels = [lbl for _, lbl, _ in present]
    x = np.arange(len(p_methods))
    rng = np.random.default_rng(7)

    # Panel A: 2D SSP, Front/ISW & 2D TL Error (Mean ± Std + Per-Seed Dots)
    ax = axes[0]
    w = 0.25
    err_specs = [
        ("ssp_2d_rmse_ms", "#1f77b4", -w, "2D SSP RMSE (m/s)"),
        ("ssp_front_rmse_ms", "#2ca02c", 0.0, "ISW/Front RMSE (m/s)"),
        ("tl_2d_rmse_db", "#ff7f0e", w, "2D TL RMSE (dB)"),
    ]
    for m_key, col_e, off, lbl_e in err_specs:
        means = [summary["per_method"][m][m_key]["mean"] for m in p_methods]
        stds = [summary["per_method"][m][m_key]["std"] for m in p_methods]
        ax.bar(x + off, means, width=w, yerr=stds, capsize=2.2, color=col_e, alpha=0.82, edgecolor="k", lw=0.4, label=lbl_e)
        for xi, m in enumerate(p_methods):
            pts = summary["per_method"][m][m_key]["values"]
            jit = rng.uniform(-0.04, 0.04, size=len(pts))
            ax.scatter(np.full(len(pts), xi + off) + jit, pts, color="k", s=10, zorder=4, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(m_labels, fontsize=8.0)
    ax.set_ylim(0.0, 8.3)
    ax.set_ylabel("Error (m/s or dB) [5 Seeds Mean ± Std]")
    ax.set_title("Suite A Multi-Seed Field Errors (n=5 Trials)")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.8, loc="upper right")

    # Panel B: Bartlett Generalization (Train, LFO, LRO)
    ax = axes[1]
    bart_specs = [
        ("bartlett_train", "#4c72b0", -w, "Train (6 freqs)"),
        ("bartlett_lfo", "#55a868", 0.0, "Blind LFO (160/310 Hz)"),
        ("bartlett_lro", "#c44e52", w, "Blind LRO (3.95 km)"),
    ]
    for b_key, col_b, off, lbl_b in bart_specs:
        means = [summary["per_method"][m][b_key]["mean"] for m in p_methods]
        stds = [summary["per_method"][m][b_key]["std"] for m in p_methods]
        ax.bar(x + off, means, width=w, yerr=stds, capsize=2.2, color=col_b, alpha=0.85, edgecolor="k", lw=0.4, label=lbl_b)
        for xi, m in enumerate(p_methods):
            pts = summary["per_method"][m][b_key]["values"]
            jit = rng.uniform(-0.04, 0.04, size=len(pts))
            ax.scatter(np.full(len(pts), xi + off) + jit, pts, color="k", s=10, zorder=4, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(m_labels, fontsize=8.0)
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("Normalized Bartlett Power [Mean ± Std]")
    ax.set_title("Multi-Seed Acoustic Matching & Generalization")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.8, loc="upper left")

    # Panel C: Paired Advantages (Improvements > 0: Base - DiffPE for errors, DiffPE - Base for Bartlett)
    ax = axes[2]
    pair_metrics = [
        ("ssp_2d_rmse_ms", "SSP2D\n(−Δ m/s)", "lower"),
        ("tl_2d_rmse_db", "TL2D\n(−Δ dB)", "lower"),
        ("bartlett_lfo", "LFO\n(+Δ Bart)", "higher"),
        ("bartlett_lro", "LRO\n(+Δ Bart)", "higher"),
    ]
    xp = np.arange(len(pair_metrics))
    pair_specs = [
        (bk, f"vs {lbl.replace(chr(10), ' ')}", col)
        for bk, lbl, col in all_specs
        if bk not in ("prior", "diff_pe") and bk in summary["paired_vs_diff_pe"]
    ]
    nb = max(1, len(pair_specs))
    wb = 0.78 / nb
    for bi, (bk, blbl, bcol) in enumerate(pair_specs):
        offs = (bi - 0.5 * (nb - 1)) * wb
        vals_mean, vals_std, all_pts = [], [], []
        for pm_key, _, pdir in pair_metrics:
            ps = summary["paired_vs_diff_pe"][bk][pm_key]
            # Convert to positive advantage (higher = Diff-PE wins)
            adv_pts = [-v if pdir == "lower" else v for v in ps["per_seed_diffs"]]
            vals_mean.append(float(np.mean(adv_pts)))
            vals_std.append(float(np.std(adv_pts, ddof=1)))
            all_pts.append(adv_pts)
        ax.bar(xp + offs, vals_mean, width=wb, yerr=vals_std, capsize=2.0, color=bcol, alpha=0.82, edgecolor="k", lw=0.4, label=blbl)
        for xi, pts in enumerate(all_pts):
            ax.scatter(np.full(len(pts), xi + offs), pts, color="k", s=10, zorder=4, alpha=0.75)
    ax.axhline(0.0, color="k", ls="--", lw=1.0)
    ax.set_xticks(xp); ax.set_xticklabels([lbl for _, lbl, _ in pair_metrics], fontsize=8.5)
    ax.set_ylim(-1.15, 3.25)
    ax.set_ylabel("Paired Advantage (Diff-PE Gain > 0)")
    ax.set_title("Paired Differences Across Same 5 Trials")
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=7.2, ncol=2, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Suite A: 5-Seed Robustness & Paired Statistics")
    parser.add_argument(
        "--seed",
        nargs="+",
        default=["all"],
        choices=[str(s) for s in SEEDS] + ["finalize", "replot", "all"],
    )
    parser.add_argument(
        "--only-methods",
        nargs="+",
        default=None,
        choices=METHODS,
        help="Optional subset of methods to run on each seed (preserving existing methods from metrics/part files).",
    )
    args = parser.parse_args()
    sel = set(args.seed)
    if "all" in sel:
        sel = {str(s) for s in SEEDS} | {"finalize"}
    run_set = set(args.only_methods) if args.only_methods else set(METHODS)

    out_dir = REPO_ROOT / "results" / "stage2"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_p = REPO_ROOT / "data" / "processed" / "synth_slope_front_s2.npz"
    base_data = generate_synthetic_slope_front_benchmark(cache_p, seed=2026)
    grid = WaveguideGrid(dz=2.0, dr=25.0, z_max=340.0, r_max=4200.0, sponge_fraction=0.22)
    ms_metrics_path = out_dir / "synth_multiseed_metrics.json"

    existing_trials: Dict[str, Dict] = {}
    if ms_metrics_path.exists():
        with open(ms_metrics_path, "r") as f:
            existing_trials = json.load(f).get("trials", {})

    def _part_path(sd: int) -> Path:
        return out_dir / f"synth_ms_part_{sd}.json"

    need_clean_ref = any((s in sel) for s in ["2027", "2028", "2029", "2030"])
    clean_ref = compute_reference_clean_pressures(seed=2026) if need_clean_ref else None

    for sd in SEEDS:
        if str(sd) not in sel:
            continue
        if sd == 2026:
            with open(out_dir / "synth_metrics.json", "r") as f:
                s26 = json.load(f)
            cfg = MULTISEED_CONFIGS[2026]
            m_res26 = dict(existing_trials.get("2026", {}).get("methods", {}))
            if _part_path(2026).exists():
                with open(_part_path(2026), "r") as f:
                    m_res26.update(json.load(f).get("methods", {}))
            for mk in METHODS:
                if mk in s26:
                    m_res26[mk] = _strip_heavy_fields(s26[mk])
            part_obj = {
                "trial_meta": {
                    "seed": 2026,
                    "snr_db": float(cfg["snr_db"]),
                    "cal_vla": float(cfg["cal_vla"]),
                    "cal_tla": float(cfg["cal_tla"]),
                    "vla_cal_coh": float(base_data["vla_cal_coh"]),
                    "tla_cal_coh": float(base_data["tla_cal_coh"]),
                    "init_vals": {str(k): float(v) for k, v in zip(base_data["init_names"], cfg["init_vals"])},
                },
                "methods": m_res26,
            }
            print("-> Loaded canonical seed=2026 directly from synth_metrics.json", flush=True)
        else:
            trial_data, trial_meta = build_multiseed_synthetic_trial(base_data, clean_ref, sd)
            print(
                f"\n================ [Suite A Multi-Seed] Trial Seed={sd} "
                f"(SNR={trial_meta['snr_db']:.1f}dB, cal=({trial_meta['cal_vla']:.2f},{trial_meta['cal_tla']:.2f}), "
                f"init c1={trial_meta['init_vals']['c_sed_top']:.0f}, h1={trial_meta['init_vals']['h_sed']:.1f}, "
                f"tla={trial_meta['init_vals']['tla_tilt_deg']:.1f}deg) ================",
                flush=True,
            )
            m_res = dict(existing_trials.get(str(sd), {}).get("methods", {}))
            if _part_path(sd).exists():
                with open(_part_path(sd), "r") as f:
                    m_res.update(json.load(f).get("methods", {}))
            if "prior" in run_set:
                m_res["prior"] = _strip_heavy_fields(run_prior_method(trial_data, grid))
            if "saga_ga" in run_set:
                m_res["saga_ga"] = _strip_heavy_fields(run_saga_method(trial_data, grid, seed=sd))
            if "gp_bo" in run_set:
                m_res["gp_bo"] = _strip_heavy_fields(run_gp_bo_method(trial_data, grid, seed=sd))
            if "turbo" in run_set:
                m_res["turbo"] = _strip_heavy_fields(run_turbo_method(trial_data, grid, seed=sd))
            if "pinn" in run_set:
                m_res["pinn"] = _strip_heavy_fields(run_pinn_method(trial_data, grid, seed=sd))
            if "ad_pe" in run_set:
                m_res["ad_pe"] = _strip_heavy_fields(run_ad_pe_method(trial_data, grid, seed=sd))
            if "diff_pe" in run_set:
                m_res["diff_pe"] = _strip_heavy_fields(run_diff_pe_method(trial_data, grid, seed=sd, run_uq=False))
            part_obj = {"trial_meta": trial_meta, "methods": m_res}

        with open(_part_path(sd), "w") as f:
            json.dump(part_obj, f, indent=2)
        print(f"-> Saved synth_ms_part_{sd}.json", flush=True)

    if "replot" in sel:
        with open(ms_metrics_path, "r") as f:
            summary = json.load(f)
        generate_multiseed_figure(summary, out_dir / "synth_multiseed_comparison.png")
        print("-> Regenerated synth_multiseed_comparison.png", flush=True)

    if "finalize" in sel:
        trials: Dict[str, Dict] = {}
        for sd in SEEDS:
            pp = _part_path(sd)
            if pp.exists():
                with open(pp, "r") as f:
                    trials[str(sd)] = json.load(f)
            elif str(sd) in existing_trials:
                trials[str(sd)] = existing_trials[str(sd)]

        present_methods = [mk for mk in METHODS if all(mk in trials[str(sd)]["methods"] for sd in SEEDS)]
        per_method: Dict[str, Dict[str, object]] = {}
        budget_stats: Dict[str, Dict[str, object]] = {}
        for mk in present_methods:
            per_method[mk] = {}
            for m_key, _ in METRIC_SPECS:
                vals = [float(trials[str(sd)]["methods"][mk][m_key]) for sd in SEEDS]
                per_method[mk][m_key] = _vec_stats(vals)
            budget_stats[mk] = {
                "n_forward_evals": _vec_stats([float(trials[str(sd)]["methods"][mk]["n_forward_evals"]) for sd in SEEDS]),
                "elapsed_s": _vec_stats([float(trials[str(sd)]["methods"][mk]["elapsed_s"]) for sd in SEEDS]),
                "pe_eval_time_s": _vec_stats([float(trials[str(sd)]["methods"][mk].get("pe_eval_time_s", trials[str(sd)]["methods"][mk]["elapsed_s"])) for sd in SEEDS]),
                "surrogate_time_s": _vec_stats([float(trials[str(sd)]["methods"][mk].get("surrogate_time_s", 0.0)) for sd in SEEDS]),
            }

        paired_vs_diff_pe: Dict[str, Dict[str, object]] = {}
        for bk in [b for b in BASELINES if b in present_methods]:
            paired_vs_diff_pe[bk] = {}
            for m_key, direction in METRIC_SPECS:
                ours_v = [float(trials[str(sd)]["methods"]["diff_pe"][m_key]) for sd in SEEDS]
                base_v = [float(trials[str(sd)]["methods"][bk][m_key]) for sd in SEEDS]
                paired_vs_diff_pe[bk][m_key] = _paired_stats(ours_v, base_v, direction)

        paired_bo_vs_saga: Dict[str, Dict[str, object]] = {}
        for ma, mb in [("gp_bo", "saga_ga"), ("turbo", "saga_ga"), ("turbo", "gp_bo")]:
            if ma in present_methods and mb in present_methods:
                key_pair = f"{ma}_vs_{mb}"
                paired_bo_vs_saga[key_pair] = {}
                for m_key, direction in METRIC_SPECS:
                    va = [float(trials[str(sd)]["methods"][ma][m_key]) for sd in SEEDS]
                    vb = [float(trials[str(sd)]["methods"][mb][m_key]) for sd in SEEDS]
                    ps = _paired_stats(va, vb, direction)
                    ps[f"{ma}_mean"] = ps.pop("diff_pe_mean")
                    ps[f"{mb}_mean"] = ps.pop("baseline_mean")
                    paired_bo_vs_saga[key_pair][m_key] = ps

        summary = {
            "seeds": SEEDS,
            "n_trials": len(SEEDS),
            "trials": trials,
            "per_method": per_method,
            "budget_stats": budget_stats,
            "paired_vs_diff_pe": paired_vs_diff_pe,
            "paired_bo_vs_saga": paired_bo_vs_saga,
        }
        with open(ms_metrics_path, "w") as f:
            json.dump(summary, f, indent=2)
        generate_multiseed_figure(summary, out_dir / "synth_multiseed_comparison.png")

        print("\n=== SUITE A 5-SEED SUMMARY (MEAN ± STD) ===")
        for mk in present_methods:
            pm = per_method[mk]
            bs = budget_stats[mk]
            print(
                f"  {mk:8s} | evals={bs['n_forward_evals']['mean']:5.1f} t={bs['elapsed_s']['mean']:5.1f}s "
                f"(pe={bs['pe_eval_time_s']['mean']:5.1f}s gp={bs['surrogate_time_s']['mean']:4.1f}s) | "
                f"SSP2D={pm['ssp_2d_rmse_ms']['mean']:.3f}±{pm['ssp_2d_rmse_ms']['std']:.3f} | "
                f"Front={pm['ssp_front_rmse_ms']['mean']:.3f}±{pm['ssp_front_rmse_ms']['std']:.3f} | "
                f"TL2D={pm['tl_2d_rmse_db']['mean']:.3f}±{pm['tl_2d_rmse_db']['std']:.3f} | "
                f"Tr={pm['bartlett_train']['mean']:.3f}±{pm['bartlett_train']['std']:.3f} | "
                f"LFO={pm['bartlett_lfo']['mean']:.3f}±{pm['bartlett_lfo']['std']:.3f} | "
                f"LRO={pm['bartlett_lro']['mean']:.3f}±{pm['bartlett_lro']['std']:.3f}"
            )


if __name__ == "__main__":
    main()
