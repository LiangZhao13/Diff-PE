"""Fast smoke tests for Stage 3 ablation switches, dense Bragg grid spec, and Laplace MC projection."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from diff_pe.inference.bayesian_uq import compute_diagonal_laplace_std, summarize_posterior
from diff_pe.models.inr import PhysicsRegularizedSSP
from diff_pe.models.mismatch import StructuredArrayMismatch
from experiments.run_ablations_real_stage3 import OOI_VARIANTS, SW_VARIANTS
from experiments.run_ablations_synth_stage3 import H1_SCAN_9PT, STRUCTURAL_VARIANTS


class TestStage3Ablations(unittest.TestCase):
    def test_ablation_variant_registries_and_9pt_bragg_grid(self) -> None:
        expected_synth = {
            "wo_siren", "1d_eof_only", "wo_hamilton", "wo_mismatch",
            "wo_residual_s4", "wo_w1_env", "single_stage_broadband",
        }
        expected_sw = {
            "sw_wo_siren_1d", "sw_wo_hamilton", "sw_wo_mismatch",
            "sw_wo_residual_s4", "sw_wo_w1_env", "sw_single_stage",
        }
        expected_ooi = {
            "ooi_wo_eof_scan_cont", "ooi_wo_w1_grad", "ooi_wo_hamilton", "ooi_wo_residual_s4",
        }
        self.assertEqual(set(STRUCTURAL_VARIANTS.keys()), expected_synth)
        self.assertEqual(set(SW_VARIANTS.keys()), expected_sw)
        self.assertEqual(set(OOI_VARIANTS.keys()), expected_ooi)
        self.assertEqual(len(H1_SCAN_9PT), 9)
        self.assertIn(23.0, H1_SCAN_9PT)
        self.assertEqual(STRUCTURAL_VARIANTS["wo_hamilton"]["w_hamilton"], 0.0)
        self.assertEqual(SW_VARIANTS["sw_wo_hamilton"]["w_hamilton"], 0.0)
        self.assertEqual(OOI_VARIANTS["ooi_wo_hamilton"]["w_hamilton"], 0.0)
        for vk, cfg in STRUCTURAL_VARIANTS.items():
            if vk != "wo_hamilton":
                self.assertEqual(cfg["w_hamilton"], 0.50)
        for vk, cfg in SW_VARIANTS.items():
            if vk != "sw_wo_hamilton":
                self.assertEqual(cfg["w_hamilton"], 0.80)
        for vk, cfg in OOI_VARIANTS.items():
            if vk != "ooi_wo_hamilton":
                self.assertEqual(cfg["w_hamilton"], 0.55)
        self.assertFalse(STRUCTURAL_VARIANTS["wo_mismatch"]["learn_mismatch"])
        self.assertFalse(SW_VARIANTS["sw_wo_mismatch"]["learn_mismatch"])
        self.assertTrue(OOI_VARIANTS["ooi_wo_eof_scan_cont"]["single_stage_no_scan"])

    def test_ssp_and_mismatch_ablation_toggles(self) -> None:
        z_eof = np.linspace(0.0, 200.0, 21)
        c_bg = np.full_like(z_eof, 1500.0)
        eof_basis = np.ones((2, 21))
        eof_stds = np.array([2.0, 1.0])

        ssp_no_siren = PhysicsRegularizedSSP(
            z_eof, c_bg, eof_basis, eof_stds, r_max=4000.0, z_max_water=200.0,
            range_dependent=False, use_neural_residual=False, dtype=torch.float32,
        )
        self.assertIsNone(ssp_no_siren.res_net)
        self.assertFalse(ssp_no_siren.range_dependent)
        r_steps = torch.linspace(0.0, 3000.0, 5)
        z_coords = torch.linspace(0.0, 200.0, 11)
        c_w, aux = ssp_no_siren(r_steps, z_coords)
        self.assertTrue(torch.allclose(aux["c_res"], torch.zeros_like(aux["c_res"])))
        self.assertEqual(c_w.shape, (5, 11))

        mis_frozen = StructuredArrayMismatch(
            vla_tilt_init_deg=1.5, tla_tilt_init_deg=35.0,
            learn_vla_tilt=False, learn_tla_tilt=False, dtype=torch.float32,
        )
        self.assertFalse(mis_frozen.vla_tilt_en.requires_grad)
        self.assertFalse(mis_frozen.tla_tilt_u.requires_grad)

    def test_diagonal_laplace_mc_projection_finite(self) -> None:
        theta_map = torch.tensor([1.0, -0.5, 0.25], dtype=torch.float32)
        prec = torch.tensor([4.0, 9.0, 16.0], dtype=torch.float32)

        def _quad_nll(x: torch.Tensor) -> torch.Tensor:
            return 0.5 * torch.sum(prec * (x - theta_map) ** 2)

        lap_stds = compute_diagonal_laplace_std(_quad_nll, theta_map, fd_eps=1e-2)
        self.assertTrue(torch.all(torch.isfinite(lap_stds)))
        expected = torch.tensor([0.5, 1.0 / 3.0, 0.25], dtype=torch.float32)
        self.assertTrue(torch.allclose(lap_stds, expected, atol=2e-2))

        gen = torch.Generator().manual_seed(2026)
        mc = theta_map.unsqueeze(0) + lap_stds.unsqueeze(0) * torch.randn((200, 3), generator=gen, dtype=torch.float32)
        summ = summarize_posterior(mc.numpy(), hpd_prob=0.95)
        self.assertEqual(summ["mean"].shape, (3,))
        self.assertTrue(np.all(summ["ci_low"] < summ["ci_high"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
