"""Stage 3 Suite B: Controlled Real-Sea-Trial Ablations on SWellEx-96 (VLA+TLA) & OOI Oregon Shelf (80 m).

Evaluates isolated single-axis ablations paired against Stage 1/2 Full Diff-PE:
  - SWellEx-96 Event S5 (`VLA+TLA`, same-(snapshot, frequency) paired diffs):
      `sw_wo_siren_1d`, `sw_wo_hamilton`, `sw_wo_mismatch`, `sw_wo_residual_s4`,
      `sw_wo_w1_env`, `sw_single_stage`, and `sw_uq_laplace` (Diagonal Laplace physical MC).
  - OOI Oregon Shelf (`80 m`, AIS ships of opportunity):
      `ooi_wo_eof_scan_cont`, `ooi_wo_w1_grad`, `ooi_wo_hamilton`, `ooi_wo_residual_s4`.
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
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from data_pipelines.swellex96 import SWELLEX_GEO_TRUTH
from diff_pe.models.priors import hamilton_density_from_vp
from experiments.run_ooi_stage1 import run_ooi_station
from experiments.run_swellex96_bench_stage2 import _paired_array_stats
from experiments.run_swellex96_stage1 import run_config

SW_CACHE = REPO_ROOT / "data" / "processed" / "swellex96_s5_multiarray.npz"
OOI_SHELF_CACHE = REPO_ROOT / "data" / "processed" / "ooi_shelf.npz"
STAGE2_SW_PATH = REPO_ROOT / "results" / "stage2" / "swellex96_bench_metrics.json"
STAGE1_OOI_PATH = REPO_ROOT / "results" / "stage1" / "ooi_metrics.json"
OUT_DIR = REPO_ROOT / "results" / "stage3"

SW_VARIANTS: Dict[str, Dict[str, object]] = {
    "sw_wo_siren_1d": {
        "name": "sw_wo_siren_1d",
        "label": "w/o SIREN & 1D",
        "use_siren": False,
        "range_dependent": False,
        "w_hamilton": 0.80,
        "learn_mismatch": True,
        "enable_residual_s4": True,
        "use_w1_env": True,
        "single_stage": False,
    },
    "sw_wo_hamilton": {
        "name": "sw_wo_hamilton",
        "label": "w/o Hamilton",
        "use_siren": True,
        "range_dependent": True,
        "w_hamilton": 0.0,
        "learn_mismatch": True,
        "enable_residual_s4": True,
        "use_w1_env": True,
        "single_stage": False,
    },
    "sw_wo_mismatch": {
        "name": "sw_wo_mismatch",
        "label": "w/o Mismatch",
        "use_siren": True,
        "range_dependent": True,
        "w_hamilton": 0.80,
        "learn_mismatch": False,
        "enable_residual_s4": True,
        "use_w1_env": True,
        "single_stage": False,
    },
    "sw_wo_residual_s4": {
        "name": "sw_wo_residual_s4",
        "label": "w/o Residual S4",
        "use_siren": True,
        "range_dependent": True,
        "w_hamilton": 0.80,
        "learn_mismatch": True,
        "enable_residual_s4": False,
        "use_w1_env": True,
        "single_stage": False,
    },
    "sw_wo_w1_env": {
        "name": "sw_wo_w1_env",
        "label": "w/o W1 Env",
        "use_siren": True,
        "range_dependent": True,
        "w_hamilton": 0.80,
        "learn_mismatch": True,
        "enable_residual_s4": True,
        "use_w1_env": False,
        "single_stage": False,
    },
    "sw_single_stage": {
        "name": "sw_single_stage",
        "label": "Single-Stage",
        "use_siren": True,
        "range_dependent": True,
        "w_hamilton": 0.80,
        "learn_mismatch": True,
        "enable_residual_s4": True,
        "use_w1_env": True,
        "single_stage": True,
    },
}

OOI_VARIANTS: Dict[str, Dict[str, object]] = {
    "ooi_wo_eof_scan_cont": {
        "name": "ooi_wo_eof_scan_cont",
        "label": "Single-Stage w/o Scan",
        "single_stage_no_scan": True,
        "use_w1_grad": True,
        "w_hamilton": 0.55,
        "enable_residual_s4": True,
    },
    "ooi_wo_w1_grad": {
        "name": "ooi_wo_w1_grad",
        "label": "w/o W1 & Grad-TL",
        "single_stage_no_scan": False,
        "use_w1_grad": False,
        "w_hamilton": 0.55,
        "enable_residual_s4": True,
    },
    "ooi_wo_hamilton": {
        "name": "ooi_wo_hamilton",
        "label": "w/o Hamilton",
        "single_stage_no_scan": False,
        "use_w1_grad": True,
        "w_hamilton": 0.0,
        "enable_residual_s4": True,
    },
    "ooi_wo_residual_s4": {
        "name": "ooi_wo_residual_s4",
        "label": "w/o Residual S4",
        "single_stage_no_scan": False,
        "use_w1_grad": True,
        "w_hamilton": 0.55,
        "enable_residual_s4": False,
    },
}

SW_PHYS_TRUTH = {
    "h_sed": SWELLEX_GEO_TRUTH["h_sed"],
    "c_sed_top": SWELLEX_GEO_TRUTH["c_sed_top"],
    "c_sed_bot": SWELLEX_GEO_TRUTH["c_sed_bot"],
    "rho_sed": SWELLEX_GEO_TRUTH["rho_sed"],
    "alpha_sed": SWELLEX_GEO_TRUTH["alpha_sed"],
    "c_mud_top": SWELLEX_GEO_TRUTH["c_mud_top"],
    "tla_tilt_deg": 43.5,
}
SW_UQ_PARAM_NAMES = ["h_sed", "c_sed_top", "c_sed_bot", "rho_sed", "alpha_sed", "c_mud_top", "tla_tilt_deg", "vla_tilt_deg", "l_tow_m"]


def _part_path(name: str) -> Path:
    return OUT_DIR / f"real_ablation_part_{name}.json"


def _save_part(name: str, payload: Dict[str, object]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(_part_path(name), "w") as f:
        json.dump(payload, f, indent=2)


def _ham_residual(geo_map: Dict[str, float]) -> float:
    rho_ham = float(hamilton_density_from_vp(torch.tensor(float(geo_map["c_sed_top"]), dtype=torch.float32)).item())
    return float(abs(float(geo_map["rho_sed"]) - rho_ham))


def _enrich_sw_entry(res: Dict[str, object]) -> Dict[str, object]:
    out = dict(res)
    gm = out["geo_map"]
    out["hamilton_residual"] = _ham_residual(gm)
    out["h_sed_err_m"] = float(abs(gm["h_sed"] - SWELLEX_GEO_TRUTH["h_sed"]))
    out["c_sed_top_err_ms"] = float(abs(gm["c_sed_top"] - SWELLEX_GEO_TRUTH["c_sed_top"]))
    out["tla_tilt_err_deg"] = float(abs(out["tla_tilt_deg"] - 43.5))
    return out


def _compact_ooi_entry(res: Dict[str, object]) -> Dict[str, object]:
    out = {k: v for k, v in res.items() if k not in ("z_eval", "c_inv", "c_prior", "c_truth", "blind0_showcase")}
    out["hamilton_residual"] = _ham_residual(out["geo_map"])
    # Compact blind_prior/blind_inverted without huge nested tl curves
    for bk in ("blind_prior", "blind_inverted"):
        if isinstance(out.get(bk), dict):
            b = {k: v for k, v in out[bk].items() if not k.endswith("_first_blind") and not k.endswith("_first_blind_fixed")}
            if "per_ship" in b:
                b["per_ship"] = [
                    {k: v for k, v in ps.items() if k not in ("per_freq_fixed_zs", "per_freq_profiled_zs", "per_freq_half_track")}
                    for ps in b["per_ship"]
                ]
            out[bk] = b
    return out


def run_swellex_variant(vname: str, sw_data: Dict[str, np.ndarray]) -> Dict[str, object]:
    torch.manual_seed(2026)
    np.random.seed(2026)
    if vname == "sw_uq_laplace":
        print("\n================ [Stage 3 Suite B] SWellEx-96 Diagonal Laplace Physical UQ ================", flush=True)
        cfg = {"name": "sw_uq_laplace", "laplace_only": True}
        res = run_config(sw_data, arrays=("vla", "tla"), run_uq=False, compute_laplace=False, include_scores_sf=True, ablation=cfg)
        res = _enrich_sw_entry(res)
        # Keep only compact UQ + scalar check summary
        out = {
            "name": "sw_uq_laplace",
            "elapsed_s": float(res["elapsed_s"]),
            "ssp_rmse_ms": float(res["ssp_rmse_ms"]),
            "geo_map": res["geo_map"],
            "uq": res["uq"],
        }
        _save_part(vname, out)
        return out

    cfg = dict(SW_VARIANTS[vname])
    print(f"\n================ [Stage 3 Suite B] SWellEx-96 Ablation: {vname} ================", flush=True)
    res = run_config(sw_data, arrays=("vla", "tla"), run_uq=False, compute_laplace=False, include_scores_sf=True, ablation=cfg)
    res = _enrich_sw_entry(res)
    res["name"] = vname
    res["label"] = cfg["label"]
    _save_part(vname, res)
    return res


def run_ooi_variant(vname: str) -> Dict[str, object]:
    torch.manual_seed(2026)
    np.random.seed(2026)
    cfg = dict(OOI_VARIANTS[vname])
    print(f"\n================ [Stage 3 Suite B] OOI Shelf Ablation: {vname} ================", flush=True)
    res = run_ooi_station("shelf", OOI_SHELF_CACHE, run_uq=False, ablation=cfg)
    comp = _compact_ooi_entry(res)
    comp["name"] = vname
    comp["label"] = cfg["label"]
    _save_part(vname, comp)
    return comp


def finalize_real_stage3() -> Dict[str, object]:
    with open(STAGE2_SW_PATH) as f:
        full_sw = _enrich_sw_entry(json.load(f)["diff_pe"])
    with open(STAGE1_OOI_PATH) as f:
        full_ooi = _compact_ooi_entry(json.load(f)["shelf"])

    # SWellEx-96 Structural Ablations + Same-(Snap, Freq) Paired Diffs
    sw_ablations: Dict[str, Dict[str, object]] = {}
    sw_paired_vs_full: Dict[str, Dict[str, object]] = {}
    sw_scalar_deltas: Dict[str, Dict[str, float]] = {}
    for vname in SW_VARIANTS:
        p = _part_path(vname)
        if not p.exists():
            raise FileNotFoundError(f"Missing SWellEx ablation part: {p}")
        with open(p) as f:
            ab = json.load(f)
        sw_ablations[vname] = ab
        # Compute (Ablation - Full) directly via _paired_array_stats
        sw_paired_vs_full[vname] = _paired_array_stats(ab, full_sw)
        sw_scalar_deltas[vname] = {
            "ssp_rmse_ms": float(ab["ssp_rmse_ms"]) - float(full_sw["ssp_rmse_ms"]),
            "h_sed_err_m": float(ab["h_sed_err_m"]) - float(full_sw["h_sed_err_m"]),
            "c_sed_top_err_ms": float(ab["c_sed_top_err_ms"]) - float(full_sw["c_sed_top_err_ms"]),
            "hamilton_residual": float(ab["hamilton_residual"]) - float(full_sw["hamilton_residual"]),
            "vla_tilt_deg": float(ab["vla_tilt_deg"]) - float(full_sw["vla_tilt_deg"]),
            "tla_tilt_err_deg": float(ab["tla_tilt_err_deg"]) - float(full_sw["tla_tilt_err_deg"]),
            "l_tow_m": float(ab["l_tow_m"]) - float(full_sw["l_tow_m"]),
            "bartlett_train": float(ab["bartlett_train"]["overall"]) - float(full_sw["bartlett_train"]["overall"]),
            "bartlett_lfo": float(ab["bartlett_leave_freq_out"]["overall"]) - float(full_sw["bartlett_leave_freq_out"]["overall"]),
            "bartlett_lro": float(ab["bartlett_leave_range_out"]["overall"]) - float(full_sw["bartlett_leave_range_out"]["overall"]),
            "bartlett_hla": float(ab["bartlett_cross_array_hla"]["overall"]) - float(full_sw["bartlett_cross_array_hla"]["overall"]),
            "bartlett_hla_lro": float(ab["bartlett_cross_array_hla_lro"]["overall"]) - float(full_sw["bartlett_cross_array_hla_lro"]["overall"]),
        }

    # SWellEx-96 SVGD vs Diagonal Laplace physical UQ comparison
    with open(_part_path("sw_uq_laplace")) as f:
        sw_lap = json.load(f)
    svgd_uq = full_sw["uq"]
    lap_uq = sw_lap["uq"]
    sw_uq_cmp = {
        "svgd": {
            "ssp_mean_std_ms": float(svgd_uq["ssp_mean_std_ms"]),
            "ssp_95_coverage": float(svgd_uq["ssp_95_coverage"]),
            "svgd_info": svgd_uq.get("svgd_info", {}),
            "posterior": {
                k: {
                    **svgd_uq["posterior"][k],
                    "truth": SW_PHYS_TRUTH.get(k),
                    "covered": (SW_PHYS_TRUTH[k] >= svgd_uq["posterior"][k]["ci_low"] and SW_PHYS_TRUTH[k] <= svgd_uq["posterior"][k]["ci_high"]) if k in SW_PHYS_TRUTH else None,
                }
                for k in SW_UQ_PARAM_NAMES
            },
        },
        "diagonal_laplace": {
            "elapsed_s": float(lap_uq.get("elapsed_s", sw_lap.get("elapsed_s", 0.0))),
            "n_grad_evals": int(lap_uq.get("n_grad_evals", 28)),
            "ssp_mean_std_ms": float(lap_uq["ssp_mean_std_ms"]),
            "ssp_95_coverage": float(lap_uq["ssp_95_coverage"]),
            "laplace_latent_std_mean": float(lap_uq["laplace_latent_std_mean"]) if "laplace_latent_std_mean" in lap_uq else None,
            "posterior": {
                k: {
                    **lap_uq["posterior"][k],
                    "truth": SW_PHYS_TRUTH.get(k),
                    "covered": (SW_PHYS_TRUTH[k] >= lap_uq["posterior"][k]["ci_low"] and SW_PHYS_TRUTH[k] <= lap_uq["posterior"][k]["ci_high"]) if k in SW_PHYS_TRUTH else None,
                }
                for k in SW_UQ_PARAM_NAMES
            },
        },
    }

    # OOI Oregon Shelf Ablations
    ooi_ablations: Dict[str, Dict[str, object]] = {}
    ooi_deltas_vs_full: Dict[str, Dict[str, float]] = {}
    for vname in OOI_VARIANTS:
        p = _part_path(vname)
        if not p.exists():
            raise FileNotFoundError(f"Missing OOI ablation part: {p}")
        with open(p) as f:
            ab = json.load(f)
        ooi_ablations[vname] = ab
        ooi_deltas_vs_full[vname] = {
            "ssp_rmse_ms": float(ab["ssp_rmse_ms"]) - float(full_ooi["ssp_rmse_ms"]),
            "train_tl_rmse_clean_db": float(ab["train_tl_rmse_clean_db"]) - float(full_ooi["train_tl_rmse_clean_db"]),
            "residual_rms_db": float(ab["residual_rms_db"]) - float(full_ooi["residual_rms_db"]),
            "hamilton_residual": float(ab["hamilton_residual"]) - float(full_ooi["hamilton_residual"]),
            "blind_fixed_zs_rmse_db": float(ab["blind_inverted"]["mean_rmse_fixed_zs_db"]) - float(full_ooi["blind_inverted"]["mean_rmse_fixed_zs_db"]),
            "blind_fixed_zs_r": float(ab["blind_inverted"]["mean_pearson_r_fixed_zs"]) - float(full_ooi["blind_inverted"]["mean_pearson_r_fixed_zs"]),
            "blind_half_track_rmse_db": float(ab["blind_inverted"]["mean_rmse_half_track_eval_db"]) - float(full_ooi["blind_inverted"]["mean_rmse_half_track_eval_db"]),
            "blind_profiled_zs_rmse_db": float(ab["blind_inverted"]["mean_rmse_profiled_zs_db"]) - float(full_ooi["blind_inverted"]["mean_rmse_profiled_zs_db"]),
            "blind_profiled_zs_r": float(ab["blind_inverted"]["mean_pearson_r_profiled_zs"]) - float(full_ooi["blind_inverted"]["mean_pearson_r_profiled_zs"]),
        }

    summary = {
        "swellex96": {
            "full": {k: v for k, v in full_sw.items() if k not in ("z_eval", "c_inv", "c_prior", "c_truth")},
            "ablations": {vn: {k: v for k, v in ab.items() if k not in ("z_eval", "c_inv", "c_prior", "c_truth")} for vn, ab in sw_ablations.items()},
            "paired_vs_full": sw_paired_vs_full,
            "scalar_deltas_vs_full": sw_scalar_deltas,
            "uq_comparison": sw_uq_cmp,
        },
        "ooi_shelf": {
            "full": full_ooi,
            "ablations": ooi_ablations,
            "deltas_vs_full": ooi_deltas_vs_full,
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "ablation_real_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    plot_real_ablations(summary, OUT_DIR)
    return summary


def plot_real_ablations(summary: Dict[str, object], out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.6))
    sw = summary["swellex96"]
    sw_vnames = list(SW_VARIANTS.keys())
    sw_labels = [str(SW_VARIANTS[v]["label"]) for v in sw_vnames]
    y_sw = np.arange(len(sw_vnames))

    # Panel A: SWellEx-96 Same-(Snap, Freq) Paired Delta Bartlett (Ablation - Full)
    ax = axes[0, 0]
    cats = [
        ("train_overall", "Train (V+T)", "#17becf"),
        ("lfo_overall", "LFO (148-388Hz)", "#1f77b4"),
        ("lro_overall", "LRO (Blind)", "#2ca02c"),
        ("hla_hlas", "Cross HLA-S", "#9467bd"),
        ("hla_hlan", "Cross HLA-N", "#d62728"),
    ]
    bh = 0.16
    for ci, (ck, clbl, col) in enumerate(cats):
        vals = [sw["paired_vs_full"][vn][ck]["mean_diff"] for vn in sw_vnames]
        errs = [1.96 * sw["paired_vs_full"][vn][ck]["sem_diff"] for vn in sw_vnames]
        ax.barh(y_sw + (ci - 2) * bh, vals, height=bh, xerr=errs, capsize=1.8, color=col, edgecolor="k", lw=0.35, label=clbl)
    ax.axvline(0.0, color="k", lw=1.0, ls="--")
    ax.set_yticks(y_sw); ax.set_yticklabels(sw_labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Δ = Ablation − Full (mean ± 95% CI, < 0 = degradation)")
    ax.set_title("A. SWellEx-96 Same-(Snap, Freq) Paired Δ Bartlett")
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_xlim(-0.32, 0.115)
    ax.legend(fontsize=7.2, loc="lower left", ncol=1)

    # Panel B: SWellEx-96 SSP, TLA Tilt, Hamilton & h_sed Degradation
    ax = axes[0, 1]
    sd = sw["scalar_deltas_vs_full"]
    bh_b = 0.21
    d_ssp = [sd[vn]["ssp_rmse_ms"] for vn in sw_vnames]
    d_tla = [sd[vn]["tla_tilt_err_deg"] for vn in sw_vnames]
    d_ham = [sd[vn]["hamilton_residual"] * 10.0 for vn in sw_vnames]
    d_h1 = [sd[vn]["h_sed_err_m"] for vn in sw_vnames]
    ax.barh(y_sw - 1.5 * bh_b, d_ssp, height=bh_b, color="#1f77b4", edgecolor="k", lw=0.4, label="Δ SSP RMSE (m/s)")
    ax.barh(y_sw - 0.5 * bh_b, d_tla, height=bh_b, color="#e377c2", edgecolor="k", lw=0.4, label="Δ |TLA tilt − 43.5°| (deg)")
    ax.barh(y_sw + 0.5 * bh_b, d_ham, height=bh_b, color="#8c564b", edgecolor="k", lw=0.4, label="Δ Hamilton ×10 (g/cc)")
    ax.barh(y_sw + 1.5 * bh_b, d_h1, height=bh_b, color="#ff7f0e", edgecolor="k", lw=0.4, label="Δ |h1 − 23.5m| (m)")
    ax.axvline(0.0, color="k", lw=1.0, ls="--")
    ax.set_yticks(y_sw); ax.set_yticklabels(sw_labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Δ = Ablation − Full  (> 0 indicates environmental degradation)")
    ax.set_title("B. SWellEx-96 SSP, Geoacoustic, Hamilton & Tilt Shifts")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(fontsize=7.6, loc="lower right")

    # Panel C: SWellEx-96 Physical UQ (Precond SVGD vs Diag Laplace) Normalized to Truth
    ax = axes[1, 0]
    uqc = sw["uq_comparison"]
    tr_keys = ["h_sed", "c_sed_top", "c_sed_bot", "rho_sed", "alpha_sed", "c_mud_top", "tla_tilt_deg"]
    tr_lbls = ["h1", "c1_top", "c1_bot", "rho1", "alpha1", "c2_top", "TLA tilt"]
    yp = np.arange(len(tr_keys))
    for off, mk, lbl, col in [
        (-0.16, "svgd", f"Precond SVGD (SSP cov={100*uqc['svgd']['ssp_95_coverage']:.1f}%)", "#1f77b4"),
        (0.16, "diagonal_laplace", f"Diag Laplace (SSP cov={100*uqc['diagonal_laplace']['ssp_95_coverage']:.1f}%)", "#2ca02c"),
    ]:
        post = uqc[mk]["posterior"]
        ms, elo, ehi = [], [], []
        for k in tr_keys:
            p = post[k]
            tr = p["truth"]
            ms.append(p["mean"] / tr)
            elo.append((p["mean"] - p["ci_low"]) / tr)
            ehi.append((p["ci_high"] - p["mean"]) / tr)
        ax.errorbar(ms, yp + off, xerr=[elo, ehi], fmt="o", color=col, capsize=3.0, lw=1.5, ms=4.8, label=lbl)
    ax.axvline(1.0, color="k", ls="--", lw=1.1, label="Surveyed Truth (1.0)")
    ax.set_yticks(yp); ax.set_yticklabels(tr_lbls, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Posterior Mean ± 95% Equal-Tailed CI / Official Truth")
    ax.set_title("C. SWellEx-96 Physical Posterior Calibration (SVGD vs Laplace)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper right")

    # Panel D: OOI Oregon Shelf (80 m) Component Ablations
    ax = axes[1, 1]
    ooi = summary["ooi_shelf"]
    ooi_names = ["full"] + list(OOI_VARIANTS.keys())
    ooi_lbls = ["Full\nDiff-PE", "Single-Stage\nw/o Scan", "w/o W1 &\nGrad-TL", "w/o\nHamilton", "w/o Res\nS4"]
    xo = np.arange(len(ooi_names))
    bw = 0.21
    entries = [ooi["full"]] + [ooi["ablations"][v] for v in OOI_VARIANTS]
    v_ssp = [e["ssp_rmse_ms"] for e in entries]
    v_fix = [e["blind_inverted"]["mean_rmse_fixed_zs_db"] for e in entries]
    v_half = [e["blind_inverted"]["mean_rmse_half_track_eval_db"] for e in entries]
    v_prof = [e["blind_inverted"]["mean_rmse_profiled_zs_db"] for e in entries]
    ax.bar(xo - 1.5 * bw, v_ssp, width=bw, color="#17becf", edgecolor="k", lw=0.4, label="CTD SSP RMSE (m/s)")
    ax.bar(xo - 0.5 * bw, v_fix, width=bw, color="#d62728", edgecolor="k", lw=0.4, label="Blind Fixed-zs TL (dB)")
    ax.bar(xo + 0.5 * bw, v_half, width=bw, color="#ff7f0e", edgecolor="k", lw=0.4, label="Blind Half-Track TL (dB)")
    ax.bar(xo + 1.5 * bw, v_prof, width=bw, color="#1f77b4", edgecolor="k", lw=0.4, label="Blind Full-Fit TL (dB)")
    ax.set_xticks(xo); ax.set_xticklabels(ooi_lbls, fontsize=8.4)
    ymax_o = max(max(v_ssp), max(v_fix), max(v_half), max(v_prof))
    ax.set_ylim(0.0, ymax_o * 1.28)
    ax.set_ylabel("Error Metric (RMSE, lower is better)")
    ax.set_title("D. OOI Oregon Shelf (80 m) Upwelling SSP & Blind-Ship TL")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper left", ncol=2)

    fig.suptitle("Stage 3 Suite B: Controlled Real-Sea-Trial Ablations (SWellEx-96 & OOI Oregon Shelf)", fontsize=12.8, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "ablation_real_seatrials.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Real-Sea-Trial Ablations (SWellEx-96 & OOI Shelf)")
    parser.add_argument("--suite", choices=["swellex", "ooi", "all"], default="all")
    parser.add_argument(
        "--variant", nargs="+", required=True,
        choices=list(SW_VARIANTS.keys()) + ["sw_uq_laplace"] + list(OOI_VARIANTS.keys()) + ["finalize", "replot", "all"],
        help="Variant(s) or finalize/replot/all to execute",
    )
    args = parser.parse_args()

    variants: List[str] = list(args.variant)
    if "all" in variants:
        variants = []
        if args.suite in ("swellex", "all"):
            variants.extend(list(SW_VARIANTS.keys()) + ["sw_uq_laplace"])
        if args.suite in ("ooi", "all"):
            variants.extend(list(OOI_VARIANTS.keys()))
        variants.append("finalize")

    need_sw = any(v in SW_VARIANTS or v == "sw_uq_laplace" for v in variants)
    sw_data = dict(np.load(SW_CACHE, allow_pickle=False)) if need_sw else None

    for v in variants:
        if v in SW_VARIANTS or v == "sw_uq_laplace":
            run_swellex_variant(v, sw_data)
        elif v in OOI_VARIANTS:
            run_ooi_variant(v)
        elif v == "finalize":
            finalize_real_stage3()
            print(f"[Stage 3 Suite B] Finalized -> {OUT_DIR / 'ablation_real_metrics.json'}", flush=True)
        elif v == "replot":
            with open(OUT_DIR / "ablation_real_metrics.json") as f:
                summary = json.load(f)
            plot_real_ablations(summary, OUT_DIR)
            print(f"[Stage 3 Suite B] Replotted -> {OUT_DIR / 'ablation_real_seatrials.png'}", flush=True)


if __name__ == "__main__":
    main()
