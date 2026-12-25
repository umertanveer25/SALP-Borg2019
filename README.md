# SALP on Google Borg 2019 (`clusterdata_2019_a`)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset: Google Borg 2019](https://img.shields.io/badge/Dataset-Google%20Borg%202019%20(31d)-orange.svg)](https://github.com/google/cluster-data)

Reproducible code, statistical validation, publication-grade figures (600 DPI PNG + vector PDF), and 29-day benchmark results for **Size- and Lifetime-Aware Placement (SALP)** evaluated on the real **Google Borg 2019 (`clusterdata_2019_a`, 31 days / 29 consecutive `Day d -> Day d+1` pairs)** production cluster trace.

---

## Key Verified Results (`N = 29` Day-Pairs, 95% Student-$t$ CIs)

### 1. Strictly Causal Submission-Time Classification (`[req_cpu, req_mem, dur]`, $k = 4$)
All 8 classifiers use strictly causal features (submission metadata + multi-day hierarchical priors `Days 0..d-1` + same-day completed-sibling feedback `end_time < arrival`). **`XGBoost` achieves `79.72% ± 1.38%` mean accuracy across all 29 days (`29/29` pairs ≥ `70.2%`, `4.13 µs/task` inference latency)**:

| Model | Accuracy | Macro-F1 | Balanced Acc | Train (s) | Infer (µs) | 29-Day Min–Max |
|---|---|---|---|---|---|---|
| **LR** | 78.89% ± 1.39% | 74.30% ± 1.80% | 74.92% ± 1.80% | 20.0 ± 14.6 | 0.61 ± 0.13 | 66.3% – 84.1% |
| **RF** | 78.68% ± 1.34% | 74.32% ± 1.75% | 74.86% ± 1.84% | 17.9 ± 2.4 | 7.77 ± 1.06 | 68.2% – 85.0% |
| **HGB** | 78.46% ± 2.16% | 74.64% ± 1.89% | 75.60% ± 1.92% | 20.9 ± 3.9 | 17.26 ± 2.77 | 59.2% – 85.3% |
| **LGBM** | 79.13% ± 1.75% | 74.93% ± 1.70% | 75.98% ± 1.73% | 14.6 ± 1.9 | 30.80 ± 3.39 | 69.0% – 85.1% |
| **`XGB`** | **79.72% ± 1.38%** | **75.04% ± 1.68%** | **76.21% ± 1.71%** | 17.2 ± 1.9 | 4.13 ± 0.34 | **70.2% – 85.1%** |
| **CatBoost** | 78.83% ± 1.85% | 74.68% ± 1.83% | 75.69% ± 1.87% | 37.5 ± 3.8 | 1.26 ± 0.14 | 64.8% – 84.8% |
| **MLP** | 79.51% ± 1.61% | 74.63% ± 1.81% | 75.86% ± 1.85% | 58.6 ± 14.4 | 2.06 ± 0.33 | 68.3% – 85.6% |
| **Ensemble4** | 79.21% ± 1.80% | 75.03% ± 1.77% | 76.12% ± 1.78% | 90.1 ± 10.6 | 53.45 ± 5.72 | 65.9% – 85.3% |

### 2. 29-Day SOTA & Zakarya Placement Comparison (`p_H = 0.0000`, Holm–Bonferroni Corrected)
Evaluated across **55%**, **75%**, and **90%** cluster allocation levels against `FF`, `OC` (`CoLocateMe`, *IEEE TSC 2022*), `BackFillMe` (*IEEE TSC 2025*), and `LAVA` (*2024/25*):
- **75% Load:** `SALP-A-Tuned` reduces energy by **`-7.80%`** vs. `FF` (`-9.71%` vs. `OC`, **`-8.12%` vs. `BackFillMe`**, **`-11.11%` vs. `LAVA`**, `28–29/29` wins, `p_H = 0.0000`).
- **EPC Index:** `SALP-PA-Q` achieves the lowest Energy–Performance–Cost index across all loads (**`0.786`**, **`0.684`**, **`0.674`**) and cuts Mean Slowdown from `16.894` (`FF`) to **`10.811`** at 75% load.

---

## Repository Structure

```text
salp-borg2019/
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── src/salp/
│   ├── data_cache.py          # Borg 2019 (clusterdata_2019_a) resumable trace downloader & cache
│   ├── features.py            # Strictly causal 82-feature builder (priors + completed-sibling feedback)
│   ├── ml_benchmark.py        # 29-day checkpointed 8-model classification benchmark
│   └── ablation_stats.py      # 29-day Wilcoxon+Holm tests, k=2..6 justification, XGB feature ablation
├── scripts/
│   ├── draw_workflow.py       # Fig 1: 4-Stage SALP Architecture (600 DPI PNG + Vector PDF)
│   ├── make_v2_figures.py     # Figs 2, 4, 5: Workload skew, policies across loads, 29-day stability
│   ├── update_fig3_and_summary.py # Fig 3: XGBoost confusion matrix & 8-model comparison
│   ├── make_fig7_fig8.py      # Figs 7–8: Feature ablation/importance & k-selection/policy ablation
│   ├── merge_v2_borg.py       # 29-day v2 simulation aggregator + Wilcoxon/Holm stats
│   └── merge_sota_29d.py      # Fig 6 & 29-day SOTA aggregator (BackFillMe, LAVA, OC)
├── results/                   # Complete verified JSON summaries & Markdown reports (N=29)
├── figures/                   # All 8 publication-grade figures (600 DPI PNG + Vector PDF)
└── tests/
    └── test_salp_repo.py      # Automated validation of causal features, stats, results, and figures
```

---

## Publication Figures (`figures/`)

| Figure | Description | Files |
|---|---|---|
| **Fig 1** | 4-Stage SALP Workflow & Architecture | [`fig1_workflow.png`](figures/fig1_workflow.png) / [`.pdf`](figures/fig1_workflow.pdf) |
| **Fig 2** | Borg 2019 Workload Skew & 31-Day Trace Dynamics | [`fig2_workload_29d.png`](figures/fig2_workload_29d.png) / [`.pdf`](figures/fig2_workload_29d.pdf) |
| **Fig 3** | XGBoost Confusion Matrix & 8-Model ML Performance | [`fig3_confusion.png`](figures/fig3_confusion.png) / [`.pdf`](figures/fig3_confusion.pdf) |
| **Fig 4** | Policy Comparison Across 55%, 75%, and 90% Load | [`fig4_policies_load.png`](figures/fig4_policies_load.png) / [`.pdf`](figures/fig4_policies_load.pdf) |
| **Fig 5** | Per-Day Energy Stability Across All 29 Day-Pairs | [`fig5_day_stability.png`](figures/fig5_day_stability.png) / [`.pdf`](figures/fig5_day_stability.pdf) |
| **Fig 6** | Direct 29-Day SOTA Comparison (`BackFillMe`, `LAVA`, `OC`) | [`fig6_sota_29d.png`](figures/fig6_sota_29d.png) / [`.pdf`](figures/fig6_sota_29d.pdf) |
| **Fig 7** | 29-Day `XGBoost` Feature Ablation & Top-12 Importances | [`fig7_ablation_importance.png`](figures/fig7_ablation_importance.png) / [`.pdf`](figures/fig7_ablation_importance.pdf) |
| **Fig 8** | Cluster Count Selection ($k=2..6$) & Scheduler Ablation | [`fig8_k_policy_ablation.png`](figures/fig8_k_policy_ablation.png) / [`.pdf`](figures/fig8_k_policy_ablation.pdf) |

---

## Quickstart & Verification

```bash
# 1. Install dependencies (using uv or pip)
pip install -r requirements.txt

# 2. Run automated repository, causality, and results verification tests
pytest -v
```

*(Literature cross-referencing metadata verified via OpenAlex, CC0 1.0.)*
