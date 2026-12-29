# Verified Section VIII Statistics (Deterministic Reproduction)
**Generated:** `2026-12-28T19:06:26Z` | **Script:** `scripts/reproduce_section8_stats.py`
**Labels:** eval/ai_draft_labels/draft_labels_score_format.json (AI-generated silver-standard; NO human adjudication)

## 1. Strict `json.loads()` (`26c / 728 cells` vs `20c / 560 cells`) & Wilson 95% CIs
| Set | TP/FP/FN | P [95% CI] | R | uF1 | BalAcc (26c/20c) | MCC (26c/20c) |
|---|---:|---:|---:|---:|---:|---:|
| `base_raw` | 129/69/127 | 0.651 [0.583, 0.714] | 0.504 | 0.568 | 0.679 / 0.638 | 0.384 / 0.289 |
| `adapter_raw` | 63/32/193 | 0.663 [0.563, 0.750] | 0.246 | 0.359 | 0.589 / 0.570 | 0.253 / 0.187 |
| `qwen35_4b_raw` | 99/47/157 | 0.678 [0.599, 0.748] | 0.387 | 0.492 | 0.644 / 0.618 | 0.342 / 0.268 |
| `base_inter_adapter` | 39/16/217 | 0.709 [0.579, 0.812] | 0.152 | 0.251 | 0.559 / 0.550 | 0.214 / 0.167 |
| `base_inter_qwen35` | 70/16/186 | 0.814 [0.719, 0.882] | 0.273 | 0.409 | 0.620 / 0.610 | 0.354 / 0.305 |
| `three_way_majority` | 99/30/157 | 0.767 [0.687, 0.832] | 0.387 | 0.514 | 0.662 / 0.644 | 0.404 / 0.341 |
| `three_way_union` | 176/111/80 | 0.613 [0.556, 0.668] | 0.688 | 0.648 | 0.726 / 0.663 | 0.442 / 0.325 |
| `base_plus_active_ns_patched` | 147/69/109 | 0.681 [0.616, 0.739] | 0.574 | 0.623 | 0.714 / 0.674 | 0.447 / 0.355 |
| `adapter_plus_active_ns_patched` | 89/32/167 | 0.736 [0.651, 0.806] | 0.348 | 0.472 | 0.640 / 0.621 | 0.359 / 0.293 |
| `dual_plus_active_ns_patched` | 165/85/91 | 0.660 [0.599, 0.716] | 0.644 | 0.652 | 0.732 / 0.682 | 0.467 / 0.366 |

## 2. Unified Holm-Bonferroni (`k = 10` Cell-Level McNemar)
| Comparison | b/c | p_raw | p_holm (k=10) |
|---|---:|---:|---:|
| `adapter+active NS vs adapter_raw` | 25/1 | 8.05e-07 | 8e-06 |
| `base+active NS vs base_raw` | 16/0 | 3.05e-05 | 0.000275 |
| `base_raw vs adapter_raw` | 106/77 | 0.038178 | 0.229068 |
| `base+active NS vs adapter+active NS` | 92/71 | 0.116954 | 0.58477 |
| `dual_raw vs base_raw` | 24/16 | 0.268187 | 1 |
| `dual+active NS vs base+active NS` | 19/16 | 0.735879 | 1 |
| `qwen35_4b+active NS vs qwen35_4b_raw` | 15/2 | 0.00235 | 0.0188 |
| `base_raw vs qwen35_4b_raw` | 90/82 | 0.593654 | 1 |
| `dual+active NS vs base_raw` | 35/16 | 0.010971 | 0.076797 |
| `dual+active NS vs qwen35_4b+active NS` | 96/82 | 0.32988 | 1 |

## 3. Cluster-Level Paired Per-Policy F1 (`N = 28`, 10k Bootstrap)
| Comparison | W/L/T | Δmean F1 (`d_z`) | `sign_p` | `Wilcoxon p` | `paired_t p` | `ΔuF1` 95% Boot CI |
|---|---:|---:|---:|---:|---:|---:|
| `base_raw - adapter_raw` | 23/5/0 | +0.217 (+1.062) | 0.000912 | 8.6e-05 | 6e-06 | [+0.1313, +0.2830] |
| `base_raw - qwen35_4b_raw` | 21/7/0 | +0.077 (+0.548) | 0.012541 | 0.006952 | 0.00737 | [+0.0250, +0.1274] |
| `qwen35_4b_raw - adapter_raw` | 20/8/0 | +0.140 (+0.532) | 0.035698 | 0.003967 | 0.008989 | [+0.0340, +0.2269] |
| `union(base,adap) - base_raw` | 18/5/5 | +0.048 (+0.698) | 0.010622 | 0.001333 | 0.000983 | [+0.0267, +0.0769] |
| `base+NS_pat - base_raw` | 16/0/12 | +0.052 (+1.029) | 3.1e-05 | 0.000477 | 9e-06 | [+0.0369, +0.0723] |
| `adap+NS_pat - adap_raw` | 18/0/10 | +0.115 (+0.988) | 8e-06 | 0.000213 | 1.6e-05 | [+0.0745, +0.1546] |
| `q35+NS_pat - q35_raw` | 13/0/15 | +0.057 (+0.801) | 0.000244 | 0.001662 | 0.000236 | [+0.0339, +0.0838] |
| `dual+NS_pat - base+NS_pat` | 13/7/8 | +0.028 (+0.412) | 0.26318 | 0.038269 | 0.037934 | [+0.0062, +0.0542] |

## 4. Exact 80% Power MDE (Non-Central *t* & Exact Sign Test)
- `N27_alpha_0.05`: exact NCT `d_z ≥ 0.5601` | exact sign test `k_crit=7`, `p_win=0.7873`, equiv `d_z=0.7971`
- `N27_alpha_0.05_div6`: exact NCT `d_z ≥ 0.7183` | exact sign test `k_crit=6`, `p_win=0.8201`, equiv `d_z=0.9157`
- `N27_alpha_0.05_div10`: exact NCT `d_z ≥ 0.7604` | exact sign test `k_crit=5`, `p_win=0.8522`, equiv `d_z=1.0459`
- `N28_alpha_0.05`: exact NCT `d_z ≥ 0.5492` | exact sign test `k_crit=8`, `p_win=0.7630`, equiv `d_z=0.7161`
- `N28_alpha_0.05_div6`: exact NCT `d_z ≥ 0.7035` | exact sign test `k_crit=6`, `p_win=0.8267`, equiv `d_z=0.9412`
- `N28_alpha_0.05_div10`: exact NCT `d_z ≥ 0.7444` | exact sign test `k_crit=6`, `p_win=0.8267`, equiv `d_z=0.9412`

## 5. Live Patched `statutory_engine_no_m06` (`N=28` vs `N=27`)
- `N28_se_no_m06_patched`: TP=32, FP=0, P=1.000 [0.893, 1.000], uF1=0.222, MCC=0.291
- `N27_se_no_m06_patched`: TP=32, FP=0, P=1.000 [0.893, 1.000], uF1=0.229, MCC=0.296
- `N28_se_all_patched`: TP=34, FP=23, P=0.597 [0.467, 0.714], uF1=0.217, MCC=0.149
- `N27_se_all_patched`: TP=34, FP=22, P=0.607 [0.476, 0.724], uF1=0.224, MCC=0.156
- `N28_scl_regex_patched`: TP=10, FP=0, P=1.000 [0.722, 1.000], uF1=0.075, MCC=0.160
