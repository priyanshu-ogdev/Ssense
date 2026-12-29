#!/usr/bin/env python3
"""
generate_verified_paper_figures.py
==================================
Rebuilds all schematic and empirical evaluation figures for `ssense_dpdp.md`
directly from verified, saved evaluation JSON outputs (zero hardcoded Ssense
result arrays). Preserves the original pastel-serif IEEE schematic visual style
for Figs. 1–3 while fixing stale labels, overflows, and arrow-text overlaps,
and generates publication-grade Figs. 4–7 from live JSON logs.

Outputs (PNG @ 300 DPI + SVG):
  docs/paper/figures_verified/
    fig1_overall_architecture.{png,svg}
    fig2_training_alignment_pipeline.{png,svg}
    fig3_three_step_deductive_chain.{png,svg}
    fig4_model_benchmark_comparison.{png,svg}
    fig5_omission_ablation_and_complementarity.{png,svg}
    fig6_edge_latency_profile.{png,svg}
    fig7_apliance_table5_reaudit.{png,svg}

Also refreshes the matching schematic PNGs in docs/paper/figures/.

Usage:
  python scripts/generate_verified_paper_figures.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "docs" / "figures"
LEGACY_FIG_DIR = REPO_ROOT / "docs" / "paper" / "figures"  # skipped if absent
BENCH_REPORT = REPO_ROOT / "docs" / "evaluation" / "industry_report" / "benchmark_report.json"
RUN3_UNIFIED = REPO_ROOT / "docs" / "evaluation" / "run3_unified_summary_n28.json"
RUN3_BASE_V3 = REPO_ROOT / "docs" / "evaluation" / "metrics_run3_4bit_n28_v3" / "multi_layer_metrics.json"
RUN3_ADAP_V3 = REPO_ROOT / "docs" / "evaluation" / "metrics_run3_adapter_4bit_n28_v3" / "multi_layer_metrics.json"
QWEN35_V3 = REPO_ROOT / "docs" / "evaluation" / "metrics_qwen35_4b_n28_v3" / "multi_layer_metrics.json"

# ── Visual Style (matches original serif pastel schematic aesthetic) ─────────
C_GRAY = "#EFEFEF"
C_PEACH = "#FBE8D3"
C_BLUE = "#DCE8F7"
C_GREEN = "#DCEFD8"
C_RED = "#F5D6D6"
C_BORDER = "#2F3437"
C_ARROW = "#2F3437"

# Colorblind-safe IEEE chart palette
P_NAVY = "#1F4E79"
P_BLUE = "#4C72B0"
P_TEAL = "#2A9D8F"
P_ORANGE = "#D97706"
P_RED = "#C44E52"
P_PURPLE = "#6C5B7B"
P_SLATE = "#64748B"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.9,
})


def save_fig(fig: plt.Figure, stem: str, mirror_to_legacy: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{stem}.png"
    svg_path = OUT_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.18, facecolor="white")
    if mirror_to_legacy:
        LEGACY_FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(LEGACY_FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    print(f"[OK] {stem}.png + .svg" + (" (+ mirrored)" if mirror_to_legacy else ""))


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    facecolor: str = C_GRAY,
    title_size: float = 10.2,
    body_size: float = 8.6,
    rounding: float = 0.08,
    lw: float = 1.4,
    title_bold: bool = True,
) -> None:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=C_BORDER,
        linewidth=lw,
        zorder=2,
    )
    ax.add_patch(patch)
    cx, cy = x + w / 2, y + h / 2
    if body:
        ax.text(
            cx, cy + h * 0.16, title,
            ha="center", va="center",
            fontsize=title_size,
            fontweight="bold" if title_bold else "normal",
            color="#111827", zorder=3,
        )
        ax.text(
            cx, cy - h * 0.15, body,
            ha="center", va="center",
            fontsize=body_size,
            color="#1F2937", linespacing=1.32, zorder=3,
        )
    else:
        ax.text(
            cx, cy, title,
            ha="center", va="center",
            fontsize=title_size,
            fontweight="bold" if title_bold else "normal",
            color="#111827", linespacing=1.30, zorder=3,
        )


def draw_arrow(
    ax: plt.Axes,
    start: Tuple[float, float],
    end: Tuple[float, float],
    label: str = "",
    label_pos: Tuple[float, float] | None = None,
    linestyle: str = "-",
    lw: float = 1.5,
) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.55,head_width=0.35",
            color=C_ARROW,
            lw=lw,
            linestyle=linestyle,
            shrinkA=2,
            shrinkB=2,
        ),
        zorder=4,
    )
    if label:
        lx, ly = label_pos if label_pos else ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        ax.text(
            lx, ly, label,
            ha="center", va="center",
            fontsize=8.2, style="italic", color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92),
            zorder=5,
        )


# ── Figure 1: Overall Architecture (matches original schematic) ──────────────
def build_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(11.2, 6.6))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 6.6)
    ax.axis("off")

    ax.text(5.6, 6.26, "Overall architecture of Ssense (schematic)", ha="center", va="center",
            fontsize=14, fontweight="bold", color="#111827")

    # Top row
    draw_box(
        ax, 0.35, 3.85, 2.95, 2.05,
        "Browser extension\n(Manifest V3)",
        "Extractor · Service worker\nSidepanel · Chat widget\nNo weights, no policy text",
        facecolor=C_GRAY, title_size=10.3, body_size=8.6,
    )
    draw_box(
        ax, 3.95, 4.45, 3.05, 1.40,
        "Signed API (HTTPS/SSE)",
        "HMAC-SHA256 · nonce replay\n30-sec timestamp window",
        facecolor=C_PEACH, title_size=9.8, body_size=8.5,
    )
    draw_box(
        ax, 7.65, 3.45, 3.20, 2.45,
        "Inference server (FastAPI)",
        "5-bucket Router + Statutory Engine\nPolicy fetcher (SSRF-safe, TLS)\nHybrid RAG (BM25 + BGE + RRF)\nSLM: Qwen2.5-7B + rsLoRA\nVerifier + Schema Gate + SCL",
        facecolor=C_BLUE, title_size=10.1, body_size=8.2,
    )

    # Bottom row
    draw_box(
        ax, 0.35, 1.35, 2.95, 1.95,
        "Network enforcement",
        "declarativeNetRequest\nHeader rewriting\nAPI spoofing · GPC signal\nDOM overlay removal",
        facecolor=C_GREEN, title_size=10.1, body_size=8.5,
    )
    draw_box(
        ax, 3.95, 0.45, 3.05, 1.55,
        "Offline training & eval",
        "Data Forge · SFT · SimPO\nSHA-256 eval harness\n(0 B cloud egress)",
        facecolor=C_GRAY, title_size=9.9, body_size=8.4,
    )
    draw_box(
        ax, 7.65, 1.75, 3.20, 1.30,
        "Statutory knowledge",
        "143-entry tree (Rules 1–23)\n237-chunk RAG index\nSplit JSON schemas (v2)",
        facecolor=C_PEACH, title_size=9.8, body_size=8.4,
    )
    draw_box(
        ax, 7.65, 0.35, 3.20, 1.05,
        "Audit & user stores",
        "SQLite WAL (hash + JSON only;\nSHA-256 key / enc. HMAC)",
        facecolor=C_GRAY, title_size=9.6, body_size=8.1,
    )

    # Arrows
    draw_arrow(ax, (3.32, 5.10), (3.93, 5.15))
    draw_arrow(ax, (7.02, 5.15), (7.63, 4.95))
    draw_arrow(ax, (7.63, 4.02), (3.32, 4.02), label="JSON audit report", label_pos=(5.48, 4.18))
    draw_arrow(ax, (1.82, 3.83), (1.82, 3.32), label="violations", label_pos=(1.82, 3.57))
    draw_arrow(ax, (9.25, 3.43), (9.25, 3.07))
    draw_arrow(ax, (9.25, 1.73), (9.25, 1.42))
    draw_arrow(ax, (7.02, 1.25), (7.63, 3.90), linestyle="--", lw=1.35)

    save_fig(fig, "fig1_overall_architecture", mirror_to_legacy=True)


# ── Figure 2: Training & Alignment Pipeline (fixed overflow + honest MinHash) ─
def build_fig2_training() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    ax.text(6.1, 4.56, "Training and alignment pipeline", ha="center", va="center",
            fontsize=14, fontweight="bold", color="#111827")

    w, h, y_top = 2.08, 2.00, 2.18
    xs = [0.25, 2.65, 5.05, 7.45, 9.85]
    specs = [
        ("Statute corpus", "44 sections\nRules 1–23\n237 RAG chunks", C_PEACH),
        ("Teacher forge", "Qwen2-72B-FP8\ngenerate / filter\n3-step traces", C_GRAY),
        ("Pair builder", "chosen vs. rejected\n(loophole & citation\ndefect injection)", C_GRAY),
        ("Phase 1: SFT", "rsLoRA (r=128, α=128)\nresponse-only loss\n4 epochs", C_BLUE),
        ("Phase 2: SimPO", "reference-free\nβ = 2.0 / 1.0, γ = 0.5\n2 epochs", C_BLUE),
    ]
    for x, (t, b, fc) in zip(xs, specs):
        draw_box(ax, x, y_top, w, h, t, b, facecolor=fc, title_size=9.5, body_size=8.1)
    for i in range(4):
        draw_arrow(ax, (xs[i] + w + 0.02, y_top + h / 2), (xs[i + 1] - 0.02, y_top + h / 2))

    # Bottom row (no overflow!)
    draw_box(
        ax, xs[2], 0.32, w, 1.25,
        "MinHash 7-gram LSH",
        "Designed for dedup;\nraw .jsonl unavailable\n(overlap unchecked)",
        facecolor=C_RED, title_size=8.9, body_size=7.7,
    )
    draw_box(
        ax, xs[3], 0.32, w, 1.25,
        "VRAM airlock",
        "Process restart\nbetween SFT & SimPO",
        facecolor=C_GRAY, title_size=9.1, body_size=7.9,
    )
    draw_box(
        ax, xs[4], 0.32, w, 1.25,
        "Artifact export",
        "PEFT rsLoRA adapters\n(optional BF16 merge;\n4-bit NF4 on edge)",
        facecolor=C_GREEN, title_size=9.1, body_size=7.8,
    )

    draw_arrow(ax, (xs[2] + w / 2, 1.59), (xs[2] + w / 2, y_top - 0.02))
    draw_arrow(ax, (xs[3] + w / 2, y_top - 0.02), (xs[3] + w / 2, 1.59))
    draw_arrow(ax, (xs[4] + w / 2, y_top - 0.02), (xs[4] + w / 2, 1.59))

    save_fig(fig, "fig2_training_alignment_pipeline", mirror_to_legacy=True)


# ── Figure 3: Three-Step Deductive Chain (fixed overlapping arrow labels) ─────
def build_fig3_chain() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 6.5))
    ax.set_xlim(0, 9.8)
    ax.set_ylim(0, 6.55)
    ax.axis("off")

    draw_box(ax, 2.25, 5.22, 4.90, 0.72, "Candidate violation + verbatim evidence quote", facecolor=C_GRAY, title_size=9.3)

    steps = [
        (3.82, "Step 1 · Active-claim analysis", "Grounded in an affirmative statement\n(substring-verified via VEGA)?", "omission_check = true\nor fabricated quote: DROP", "affirmative"),
        (2.40, "Step 2 · Statutory match", "Quote maps to valid provision in\nU_DPDP (Secs. 1–44, Rules 1–23)?", "Unknown section / enum\nor foreign bleed: DROP", "valid"),
        (0.98, "Step 3 · Semantic justification + SCL", "No statutory safe-harbour excuse\n(PMLA, RBI, SEBI, Sec. 17)?", "Safe harbour\nmatched: DROP", "no excuse"),
    ]
    for y, t, b, drop_txt, _ in steps:
        draw_box(ax, 2.25, y, 4.90, 0.96, t, b, facecolor=C_BLUE, title_size=9.8, body_size=8.4)
        draw_box(ax, 7.38, y, 2.15, 0.96, drop_txt, facecolor=C_RED, title_size=8.4, title_bold=False)
        draw_arrow(ax, (7.17, y + 0.48), (7.36, y + 0.48))

    draw_arrow(ax, (4.70, 5.20), (4.70, 4.80))
    draw_arrow(ax, (4.70, 3.80), (4.70, 3.38), label="affirmative", label_pos=(4.70, 3.59))
    draw_arrow(ax, (4.70, 2.38), (4.70, 1.96), label="valid", label_pos=(4.70, 2.17))
    draw_arrow(ax, (4.70, 0.96), (4.70, 0.62), label="no excuse", label_pos=(4.70, 0.79))

    draw_box(ax, 2.25, 0.08, 4.90, 0.52, "Confirmed violation → type, severity, action", facecolor=C_GREEN, title_size=9.5)

    ax.text(5.1, 6.26, "Three-step deductive chain & Affirmative Duty Silence Filter", ha="center", va="center",
            fontsize=12.4, fontweight="bold", color="#111827")

    save_fig(fig, "fig3_three_step_deductive_chain", mirror_to_legacy=True)


# ── Figure 4: Verified Multi-Model Benchmark Comparison (2-Panel, STRICT JSON) ─
def build_fig4_benchmark(report: dict, unified: dict) -> None:
    s8 = json.loads((REPO_ROOT / "docs" / "evaluation" / "section8_stats_verified.json").read_text(encoding="utf-8"))
    r1_frozen = json.loads((REPO_ROOT / "docs" / "evaluation" / "metrics" / "run1_score_n28.json").read_text(encoding="utf-8"))["conditions_full_policy"]
    u_cond = unified["conditions"]
    def _from_s8(key: str) -> dict:
        d = s8["metrics_26c_strict"][key]
        return {"precision": d["precision"], "micro_f1": d["micro_f1"], "macro_f1": d["macro_f1_present"], "mcc": d["mcc"]}

    def _from_r1(key: str) -> dict:
        d = r1_frozen[key]
        return {"precision": d["precision"], "micro_f1": d["micro_f1"], "macro_f1": d["macro_f1_types_in_gold"], "mcc": d["mcc"]}

    # Panel (a): FROZEN run1 (Table XI) + STRICT json.loads() run3 / patched active rules (section8_stats_verified.json)
    entries = [
        ("run1\nAdapter", _from_r1("adapter_production/model")),
        ("run1\nQwen2.5-7B", _from_r1("base_production/model")),
        ("run3\nAdapter", _from_s8("adapter_raw")),
        ("run3\nQwen3.5-4B", _from_s8("qwen35_4b_raw")),
        ("run3\nQ3.5+NS", _from_s8("qwen35_4b_plus_active_ns_patched")),
        ("run3\nQ2.5 raw", _from_s8("base_raw")),
        ("run3\nQ2.5+NS", _from_s8("base_plus_active_ns_patched")),
        ("Dual+NS*\n(explor.)", _from_s8("dual_plus_active_ns_patched")),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})

    labels = [e[0] for e in entries]
    x = np.arange(len(labels))
    w = 0.21
    mic = [e[1]["micro_f1"] for e in entries]
    mac = [e[1]["macro_f1"] for e in entries]
    mcc = [e[1]["mcc"] for e in entries]
    pre = [e[1]["precision"] for e in entries]

    b_mic = ax1.bar(x - 1.5 * w, mic, w, label="Micro-F1", color=P_NAVY, edgecolor="white", linewidth=0.5)
    b_mac = ax1.bar(x - 0.5 * w, mac, w, label="Macro-F1 (20 types)", color=P_TEAL, edgecolor="white", linewidth=0.5)
    b_mcc = ax1.bar(x + 0.5 * w, mcc, w, label="MCC", color=P_ORANGE, edgecolor="white", linewidth=0.5)
    b_pre = ax1.bar(x + 1.5 * w, pre, w, label="Precision", color=P_SLATE, edgecolor="white", linewidth=0.5, alpha=0.88)

    for bars in (b_mic, b_mac, b_mcc):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.4, rotation=90, color="#111827")

    ax1.set_title("(a) Multi-Label Progression (Frozen run1 · Strict JSON + Active Rules; *Exploratory)")
    ax1.set_ylabel("Score")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(0, 1.15)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Label-free structural reliability (from v3 metrics directly)
    m_base = json.loads(RUN3_BASE_V3.read_text(encoding="utf-8"))["raw_output_checks"]["base_bucket_4bit"]
    m_adap = json.loads(RUN3_ADAP_V3.read_text(encoding="utf-8"))["raw_output_checks"]["adapter_bucket_4bit"]
    m_q35 = json.loads(QWEN35_V3.read_text(encoding="utf-8"))["raw_output_checks"]["Qwen__Qwen3.5-4B_bucket_4bit"]

    checks = ["VEGA\n(Grounding)", "PCVR\n(Valid Cit.)", "Raw JSON\nValid", "Strict Schema\n(pre-repair)", "No Foreign\nLexical Hit"]
    xc = np.arange(len(checks))
    wc = 0.25

    def vals(d: dict) -> List[float]:
        return [
            d["quotes_found_in_text"]["rate"] * 100.0,
            d["statute_reference_valid_rate"]["rate"] * 100.0,
            d["valid_json"]["rate"] * 100.0,
            d["schema_valid_raw"]["rate"] * 100.0,
            (1.0 - d["outputs_with_foreign_law_terms"]["rate"]) * 100.0,
        ]

    v_b, v_a, v_q = vals(m_base), vals(m_adap), vals(m_q35)
    b1 = ax2.bar(xc - wc, v_b, wc, label="Qwen2.5-7B (run3)", color=P_NAVY, edgecolor="white", linewidth=0.5)
    b2 = ax2.bar(xc, v_a, wc, label="Adapter (run3)", color=P_TEAL, edgecolor="white", linewidth=0.5)
    b3 = ax2.bar(xc + wc, v_q, wc, label="Qwen3.5-4B (4-bit)", color=P_PURPLE, edgecolor="white", linewidth=0.5)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=6.0, rotation=90, color="#111827")

    ax2.set_title("(b) Label-Free Structural Reliability (140 Buckets Each)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(checks, fontsize=7.6)
    ax2.set_ylim(75, 108)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Ssense Multi-Layer Evaluation: Classification vs. Label-Free Reliability (RTX 3060 12 GB, 4-bit NF4)", y=1.02, fontsize=12.2)
    fig.tight_layout()
    save_fig(fig, "fig4_model_benchmark_comparison")


# ── Figure 5: DPDP-M06 Omission Ablation + Per-Class Complementarity Heatmap ─
def build_fig5_ablation_heatmap(report: dict, unified: dict) -> None:
    rb = json.loads(RUN3_BASE_V3.read_text(encoding="utf-8"))["conditions"]
    q35 = json.loads(QWEN35_V3.read_text(encoding="utf-8"))["conditions"]
    pt = unified["per_type"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.2), gridspec_kw={"width_ratios": [0.95, 1.55]})

    # Panel (a): DPDP-M06 Silence-Omission Ablation (strict json.loads() from run3_unified_summary_n28.json)
    u_cond_5 = unified["conditions"]
    abl_names = [
        "Statutory Engine\n(incl. M06)",
        "Statutory Engine\n(active only)",
        "Q2.5 Full NS\n(incl. M06)",
        "Q2.5 Active NS\n(no M06)",
    ]
    abl_rows = [
        u_cond_5["statutory_engine_all"],
        u_cond_5["statutory_engine_no_m06"],
        u_cond_5["base_ver+scl+se_all"],
        u_cond_5["base_raw+scl+se_no_m06"],
    ]
    xa = np.arange(len(abl_names))
    wa = 0.25
    b_p = ax1.bar(xa - wa, [r["precision"] for r in abl_rows], wa, label="Precision", color=P_NAVY)
    b_f = ax1.bar(xa, [r["micro_f1"] for r in abl_rows], wa, label="Micro-F1", color=P_TEAL)
    b_m = ax1.bar(xa + wa, [r["mcc"] for r in abl_rows], wa, label="MCC", color=P_ORANGE)
    for bars in (b_p, b_f, b_m):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=6.7, color="#111827")

    # Annotate exact FP drop (placed cleanly in open space right of bar 1)
    fp_se_on = rb["statutory_engine_only"]["fp"]
    fp_se_off = rb["statutory_engine_no_m06"]["fp"]
    ax1.annotate(
        f"DPDP-M06 alone:\n{fp_se_on - fp_se_off}/{fp_se_on} deterministic FPs\n(p = 1.94e-5)",
        xy=(1 - wa + 0.12, abl_rows[1]["precision"]),
        xytext=(1.70, 0.86),
        arrowprops=dict(arrowstyle="->", color=P_RED, lw=1.2),
        fontsize=7.5, color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor=P_RED, lw=0.8),
    )

    ax1.set_title("(a) Silence-Omission Ablation (DPDP-M06)")
    ax1.set_ylabel("Score")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(abl_names, fontsize=7.8)
    ax1.set_ylim(0, 1.08)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Per-Violation-Type F1 Heatmap (20 present classes — UNIFORM STRICT json.loads())
    s8_5 = json.loads((REPO_ROOT / "docs" / "evaluation" / "section8_stats_verified.json").read_text(encoding="utf-8"))
    q35_pt_strict = s8_5["metrics_26c_strict"]["qwen35_4b_raw"]["per_type_f1"]
    vtypes = sorted(pt.keys(), key=lambda k: (-pt[k]["dual_ns"]["f1"], -pt[k]["gold_n"], k))
    mat = np.array([
        [
            pt[vt]["adap_raw"]["f1"],
            pt[vt]["base_raw"]["f1"],
            q35_pt_strict.get(vt, 0.0),
            pt[vt]["base_ns"]["f1"],
            pt[vt]["dual_ns"]["f1"],
        ]
        for vt in vtypes
    ])

    im = ax2.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    nice_names = {
        "BREACH_NOTIFICATION_FAILURE": "Breach Notification",
        "CHILD_CONSENT_VIOLATION": "Child Consent",
        "CONSENT_MECHANICS_VIOLATION": "Consent Mechanics",
        "CONSENT_NOT_FREE_OR_SPECIFIC": "Free / Specific Consent",
        "CROSS_BORDER_TRANSFER_VIOLATION": "Cross-Border Transfer",
        "DATA_ACCURACY_COMPLETENESS_VIOLATION": "Data Accuracy",
        "DATA_RETENTION_LIMIT_EXCEEDED": "Data Retention Limit",
        "ERASURE_NOTICE_PERIOD_VIOLATION": "Erasure Notice Period",
        "GRIEVANCE_REDRESSAL_INADEQUATE": "Grievance Redressal",
        "ILLEGAL_EXEMPTION_CLAIM": "Illegal Exemption Claim",
        "LANGUAGE_ACCESSIBILITY": "Language Accessibility",
        "LEGITIMATE_USES_ABUSE": "Legitimate Uses Abuse",
        "LOG_RETENTION_MANDATE_VIOLATION": "Log Retention Mandate",
        "NOTICE_INADEQUATE": "Notice Inadequate",
        "PENALTY_AVOIDANCE": "Penalty Avoidance",
        "PROCESSOR_ACCOUNTABILITY_VIOLATION": "Processor Accountability",
        "PURPOSE_LIMITATION_VIOLATION": "Purpose Limitation",
        "RIGHTS_IMPLEMENTATION_VIOLATION": "Rights Implementation",
        "SCOPE_APPLICATION_EVASION": "Scope Evasion",
        "SECURITY_SAFEGUARDS_MISSING": "Security Safeguards",
    }
    short_labels = [f"{nice_names.get(vt, vt.replace('_', ' ').title())} (n={pt[vt]['gold_n']})" for vt in vtypes]
    ax2.set_yticks(np.arange(len(vtypes)))
    ax2.set_yticklabels(short_labels, fontsize=7.1)
    ax2.set_xticks(np.arange(5))
    ax2.set_xticklabels(["Adapter\nraw", "Q2.5-7B\nraw", "Q3.5-4B\nraw", "Q2.5-7B\n+ NS", "Dual+NS*\n(explor.)"], fontsize=8.0, fontweight="bold")
    ax2.set_title("(b) Per-Class F1 Across 20 Present DPDP Types (Strict JSON)")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax2.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.6,
                     color="white" if val >= 0.58 else "#111827",
                     fontweight="bold" if val >= 0.60 else "normal")

    cbar = fig.colorbar(im, ax=ax2, fraction=0.032, pad=0.02)
    cbar.set_label("F1 Score", fontsize=8.5)

    fig.suptitle("Diagnostic Ablation & Per-Class Profiles (Strict JSON, N = 28; *Exploratory, n.s. vs. Q2.5+NS)", y=1.01, fontsize=12.0)
    fig.tight_layout()
    save_fig(fig, "fig5_omission_ablation_and_complementarity")


# ── Figure 6: Sovereign Edge Latency Profile (RTX 3060 12 GB) ────────────────
def build_fig6_latency(report: dict) -> None:
    p6 = report["pillars"]["pillar6_edge_hardware_scalability"]
    r3 = p6["run3_latency"]
    r1_a = p6["run1_timing"]["adapter_per_section_s"]
    r1_b = p6["run1_timing"]["base_per_section_s"]
    q35_lat = r3["sota_baselines_all"]["Qwen__Qwen3.5-4B_bucket_4bit"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9))

    # Panel (a): Per-bucket latency stats vs 45s timeout
    bucket_models = [
        ("Qwen2.5-7B\n(run3, 4-bit)", r3["base_bucket_4bit_all"]["per_bucket_latency_s"], P_NAVY),
        ("Adapter\n(run3, 4-bit)", r3["adapter_bucket_4bit_all"]["per_bucket_latency_s"], P_TEAL),
        ("Qwen3.5-4B\n(4-bit)", q35_lat["per_bucket_latency_s"], P_PURPLE),
    ]
    xb = np.arange(len(bucket_models))
    wb = 0.24
    ax1.bar(xb - wb, [m[1]["median"] for m in bucket_models], wb, label="Median", color=P_NAVY)
    ax1.bar(xb, [m[1]["mean"] for m in bucket_models], wb, label="Mean", color=P_TEAL)
    ax1.bar(xb + wb, [m[1]["p95"] for m in bucket_models], wb, label="P95", color=P_ORANGE)
    ax1.axhline(45.0, color=P_RED, linestyle="--", linewidth=1.6, label="Legacy 45 s timeout")

    for i, (_, stats, _) in enumerate(bucket_models):
        for off, key in [(-wb, "median"), (0, "mean"), (wb, "p95")]:
            v = stats[key]
            ax1.text(i + off, v + 1.0, f"{v:.1f}s", ha="center", va="bottom", fontsize=7.0)

    ax1.set_title("(a) Per-Bucket Latency vs. 45 s Timeout (4-bit NF4)")
    ax1.set_ylabel("Seconds per Bucket")
    ax1.set_xticks(xb)
    ax1.set_xticklabels([m[0] for m in bucket_models], fontsize=8.5)
    ax1.set_ylim(0, 76)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): End-to-end per-policy latency (run1 BF16+offload vs run3 4-bit GPU)
    e2e_labels = [
        "run1 Adapter\n(1-ch, BF16+RAM)",
        "run1 Base\n(1-ch, BF16+RAM)",
        "run3 Adapter\n(5-bkt, 4-bit GPU)",
        "run3 Base\n(5-bkt, 4-bit GPU)",
        "Qwen3.5-4B\n(5-bkt, 4-bit GPU)",
    ]
    e2e_means = [
        r1_a.get("mean_s", r1_a.get("mean")),
        r1_b.get("mean_s", r1_b.get("mean")),
        r3["adapter_bucket_4bit_all"]["per_policy_latency_s"]["mean"],
        r3["base_bucket_4bit_all"]["per_policy_latency_s"]["mean"],
        q35_lat["per_policy_latency_s"]["mean"],
    ]
    e2e_meds = [
        r1_a.get("median_s", r1_a.get("median")),
        r1_b.get("median_s", r1_b.get("median")),
        r3["adapter_bucket_4bit_all"]["per_policy_latency_s"]["median"],
        r3["base_bucket_4bit_all"]["per_policy_latency_s"]["median"],
        q35_lat["per_policy_latency_s"]["median"],
    ]
    xe = np.arange(len(e2e_labels))
    we = 0.34
    b_m = ax2.bar(xe - we / 2, e2e_means, we, label="Mean (s/policy)", color=P_NAVY)
    b_md = ax2.bar(xe + we / 2, e2e_meds, we, label="Median (s/policy)", color=P_TEAL)
    for bars in (b_m, b_md):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 4.0, f"{h:.0f}s",
                     ha="center", va="bottom", fontsize=7.0)

    ax2.set_title("(b) End-to-End Per-Policy Time (0 B Cloud Egress)")
    ax2.set_ylabel("Seconds per Policy")
    ax2.set_xticks(xe)
    ax2.set_xticklabels(e2e_labels, fontsize=7.3)
    ax2.set_ylim(0, 305)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Sovereign Edge Latency Telemetry on Single NVIDIA RTX 3060 (12 GB GDDR6)", y=1.02, fontsize=12.2)
    fig.tight_layout()
    save_fig(fig, "fig6_edge_latency_profile")


# ── Figure 7: Verified APLiance (arXiv:2604.10832) Table 5 Re-Audit ──────────
def build_fig7_apliance() -> None:
    # Exact verified counts from APLiance (arXiv:2604.10832v1) Appendix Table 5 (N = 25 × 16 = 400)
    # Documented in docs/evaluation/LITERATURE_BENCHMARK_MATRIX.md §1.1
    non_degen: List[Tuple[str, int, int, int, int]] = [
        # (short_label, TP, TN, FP, FN)
        ("DPO contact details", 23, 2, 0, 0),
        ("Rights exercise (§13)", 21, 2, 0, 2),
        ("Board complaint notice", 2, 22, 1, 0),
        ("Consent free (§6(1))", 24, 0, 1, 0),
        ("Rights notice (§6(4))", 22, 0, 3, 0),
        ("Easy withdrawal (§6(4))", 4, 15, 3, 3),
        ("Unambiguous consent (§6(1))", 1, 15, 3, 6),
    ]

    # Verify sum matches published Table 5 (with 9 zero-variance attrs: 7×25=175 TP, 2×25=50 TN)
    tp_tot = sum(r[1] for r in non_degen) + 175
    tn_tot = sum(r[2] for r in non_degen) + 50
    fp_tot = sum(r[3] for r in non_degen)
    fn_tot = sum(r[4] for r in non_degen)
    assert (tp_tot, tn_tot, fp_tot, fn_tot) == (272, 106, 11, 11), (tp_tot, tn_tot, fp_tot, fn_tot)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [0.9, 1.35]})

    # Panel (a): Dummy Majority-Class vs Headline Accuracy
    bars_a = ax1.bar(
        ["Zero-Variance\nShare (9/16)", "Majority-Class\nDummy (376/400)", "APLiance Report\n(378/400)"],
        [56.25, 94.00, 94.50],
        color=[P_SLATE, P_ORANGE, P_NAVY],
        width=0.56,
        edgecolor="white",
    )
    for bar in bars_a:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.2f}%",
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.annotate("+0.50 pp\n(2/400 cells)", xy=(2, 94.5), xytext=(1.35, 76.0),
                 arrowprops=dict(arrowstyle="->", color=P_RED, lw=1.2),
                 ha="center", fontsize=8.0, color="#7F1D1D",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor=P_RED, lw=0.8))
    ax1.set_title("(a) Table 5 Headline Accuracy vs. Dummy")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): F1, BalAcc, MCC on the 7 non-degenerate attributes
    labels = [r[0] for r in non_degen]
    f1s, bals, mccs = [], [], []
    for _, tp, tn, fp, fn in non_degen:
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        spec = tn / (tn + fp) if (tn + fp) else 0.0
        bal = 0.5 * (sens + spec)
        den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / den if den else 0.0
        f1s.append(f1)
        bals.append(bal)
        mccs.append(mcc)

    y = np.arange(len(labels))
    bh = 0.26
    ax2.barh(y - bh, f1s, bh, label="F1", color=P_NAVY)
    ax2.barh(y, bals, bh, label="Balanced Acc.", color=P_TEAL)
    ax2.barh(y + bh, mccs, bh, label="MCC (0 if undef.)", color=P_ORANGE)
    ax2.axvline(0.0, color="#334155", linewidth=0.9)

    for i in range(len(labels)):
        ax2.text(f1s[i] + 0.015, y[i] - bh, f"{f1s[i]:.3f}", va="center", fontsize=6.5)
        ax2.text(bals[i] + 0.015, y[i], f"{bals[i]:.3f}", va="center", fontsize=6.5)
        x_mcc = mccs[i] + 0.015 if mccs[i] >= 0 else mccs[i] - 0.015
        ax2.text(x_mcc, y[i] + bh, "undef" if (non_degen[i][2] == 0 and non_degen[i][4] == 0) else f"{mccs[i]:.3f}",
                 va="center", ha="left" if mccs[i] >= 0 else "right", fontsize=6.3)

    ax2.set_title("(b) 7 Non-Degenerate Attributes (Recomputed from Table 5)")
    ax2.set_xlabel("Metric Value")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.18, 1.18)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Independent Re-Audit of APLiance (arXiv:2604.10832) Appendix Table 5 (N = 400 Cells)", y=1.02, fontsize=12.2)
    fig.tight_layout()
    save_fig(fig, "fig7_apliance_table5_reaudit")


def main() -> int:
    report = json.loads(BENCH_REPORT.read_text(encoding="utf-8"))
    unified = json.loads(RUN3_UNIFIED.read_text(encoding="utf-8"))

    build_fig1_architecture()
    build_fig2_training()
    build_fig3_chain()
    build_fig4_benchmark(report, unified)
    build_fig5_ablation_heatmap(report, unified)
    build_fig6_latency(report)
    build_fig7_apliance()

    print(f"\nAll 7 verified paper figures written to: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
