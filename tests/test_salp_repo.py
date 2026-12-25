"""Automated verification tests for the salp-borg2019 repository."""
import json
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj.tolist()


def test_all_eight_figures_exist():
    expected = [
        "fig1_workflow",
        "fig2_workload_29d",
        "fig3_confusion",
        "fig4_policies_load",
        "fig5_day_stability",
        "fig6_sota_29d",
        "fig7_ablation_importance",
        "fig8_k_policy_ablation",
    ]
    for stem in expected:
        png = REPO / "figures" / f"{stem}.png"
        pdf = REPO / "figures" / f"{stem}.pdf"
        assert png.exists() and png.stat().st_size > 10_000, f"Missing/empty {png}"
        assert pdf.exists() and pdf.stat().st_size > 5_000, f"Missing/empty {pdf}"


def test_ml_29d_results_above_70_percent():
    data = json.loads((REPO / "results" / "borg_2019_29d_ml_reqdur.json").read_text(encoding="utf-8"))
    assert data["n_pairs"] == 29
    xgb_mean = data["summary"]["XGB"]["acc"][0]
    assert xgb_mean > 79.0
    per_pair_xgb = [r["XGB"]["acc"] * 100.0 for r in data["results"]]
    assert len(per_pair_xgb) == 29
    assert min(per_pair_xgb) >= 70.0


def test_ablation_and_k_selection_validity():
    data = json.loads((REPO / "results" / "borg_2019_29d_ablation_stats.json").read_text(encoding="utf-8"))
    ks = {d["k"]: d["silhouette"] for d in data["k_selection"]}
    assert ks[4] == max(ks.values()), "k=4 should achieve peak Silhouette"
    assert data["ablation_summary"]["ABC_Full"]["acc"][0] > 79.0
    assert len(data["top_features"]) == 15


def test_holm_bonferroni_monotonicity():
    adj = holm_bonferroni([0.001, 0.04, 0.02, 0.5])
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert adj[0] <= adj[2] <= adj[1] <= adj[3]
