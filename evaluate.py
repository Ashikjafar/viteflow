"""
Evaluation Module – Precision, Recall, Similarity Score Analysis
Author: Arun K (730923104018)
Excel Engineering College (Autonomous), Komarapalayam

Usage:
    python evaluate.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from src.recommender import RecommendationEngine

DATA_PATH   = os.path.join(os.path.dirname(__file__), "data", "products.csv")
OUTPUT_DIR  = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Ground-truth: products expected to be recommended for each query ──────────
GROUND_TRUTH = {
    "P001": ["P002", "P003", "P004", "P005", "P006"],   # Gaming Laptop → gaming accessories
    "P008": ["P009", "P010", "P011", "P007", "P012"],   # Smartphone → phone accessories
    "P014": ["P015", "P016", "P017", "P019", "P020"],   # Running Shoes → sports gear
    "P016": ["P014", "P017", "P019", "P020", "P021"],   # Yoga Mat → fitness items
    "P003": ["P001", "P002", "P004", "P006", "P026"],   # Gaming Keyboard → gaming items
}

KEYWORD_GROUND_TRUTH = {
    "gaming laptop":          ["P001", "P002", "P003", "P004", "P005"],
    "wireless earphones":     ["P007", "P022", "P012", "P004", "P008"],
    "fitness workout":        ["P014", "P016", "P017", "P019", "P020"],
    "smartphone accessories": ["P008", "P009", "P010", "P011", "P007"],
}


# ── Metrics ──────────────────────────────────────────────────────────────────

def precision_at_k(recommended: list, relevant: list, k: int) -> float:
    rec_k = recommended[:k]
    hits  = len(set(rec_k) & set(relevant))
    return hits / k if k else 0.0


def recall_at_k(recommended: list, relevant: list, k: int) -> float:
    rec_k = recommended[:k]
    hits  = len(set(rec_k) & set(relevant))
    return hits / len(relevant) if relevant else 0.0


def avg_similarity(rec_df: pd.DataFrame) -> float:
    if rec_df.empty or "similarity_score" not in rec_df.columns:
        return 0.0
    return rec_df["similarity_score"].mean()


# ── Run Evaluation ────────────────────────────────────────────────────────────

def evaluate(engine: RecommendationEngine):
    print("\n" + "="*70)
    print("  EVALUATION REPORT — Content-Based Recommendation System")
    print("="*70)

    K = 5
    product_results = []

    print(f"\n{'─'*70}")
    print(f"  {'Product ID':<10} {'Product Name':<30} {'P@5':>6} {'R@5':>6} {'Avg Sim':>8}")
    print(f"{'─'*70}")

    for pid, relevant in GROUND_TRUTH.items():
        rec_df  = engine.recommend_by_product(pid, top_n=K)
        rec_ids = rec_df["product_id"].tolist()
        p_k     = precision_at_k(rec_ids, relevant, K)
        r_k     = recall_at_k(rec_ids, relevant, K)
        avg_sim = avg_similarity(rec_df)
        name    = engine.get_product_details(pid).get("product_name", pid)[:28]
        print(f"  {pid:<10} {name:<30} {p_k:>6.2f} {r_k:>6.2f} {avg_sim:>7.1f}%")
        product_results.append({"product_id": pid, "precision": p_k,
                                 "recall": r_k, "avg_similarity": avg_sim})

    avg_p = np.mean([r["precision"]       for r in product_results])
    avg_r = np.mean([r["recall"]          for r in product_results])
    avg_s = np.mean([r["avg_similarity"]  for r in product_results])
    print(f"{'─'*70}")
    print(f"  {'AVERAGE':<41} {avg_p:>6.2f} {avg_r:>6.2f} {avg_s:>7.1f}%")
    print(f"{'─'*70}")

    # ── Keyword search evaluation ────────────────────────────────
    print(f"\n  KEYWORD SEARCH EVALUATION")
    print(f"{'─'*70}")
    print(f"  {'Query':<35} {'P@5':>6} {'R@5':>6} {'Avg Sim':>8}")
    print(f"{'─'*70}")

    kw_results = []
    for query, relevant in KEYWORD_GROUND_TRUTH.items():
        rec_df  = engine.recommend_by_query(query, top_n=K)
        rec_ids = rec_df["product_id"].tolist()
        p_k     = precision_at_k(rec_ids, relevant, K)
        r_k     = recall_at_k(rec_ids, relevant, K)
        avg_sim = avg_similarity(rec_df)
        print(f"  {query:<35} {p_k:>6.2f} {r_k:>6.2f} {avg_sim:>7.1f}%")
        kw_results.append({"query": query, "precision": p_k,
                           "recall": r_k, "avg_similarity": avg_sim})

    kw_avg_p = np.mean([r["precision"]      for r in kw_results])
    kw_avg_r = np.mean([r["recall"]         for r in kw_results])
    kw_avg_s = np.mean([r["avg_similarity"] for r in kw_results])
    print(f"{'─'*70}")
    print(f"  {'AVERAGE':<35} {kw_avg_p:>6.2f} {kw_avg_r:>6.2f} {kw_avg_s:>7.1f}%")
    print(f"{'─'*70}\n")

    plot_results(product_results, kw_results)
    return product_results, kw_results


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_results(product_results, kw_results):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor("#0f172a")

    COLORS = {
        "bar1": "#4f46e5", "bar2": "#10b981", "bar3": "#f59e0b",
        "bg": "#1e293b", "text": "#e2e8f0", "muted": "#94a3b8",
        "grid": "#334155"
    }

    def style_ax(ax, title):
        ax.set_facecolor(COLORS["bg"])
        ax.set_title(title, color=COLORS["text"], fontsize=11, fontweight="bold", pad=10)
        ax.tick_params(colors=COLORS["muted"])
        ax.spines[:].set_color(COLORS["grid"])
        ax.yaxis.grid(True, color=COLORS["grid"], linewidth=0.6, linestyle="--")
        ax.set_axisbelow(True)

    # ── Chart 1: Precision & Recall per product ──────────────────
    ax = axes[0]
    labels = [r["product_id"] for r in product_results]
    x      = np.arange(len(labels))
    w      = 0.35
    ax.bar(x - w/2, [r["precision"] for r in product_results], w,
           label="Precision@5", color=COLORS["bar1"], alpha=.9)
    ax.bar(x + w/2, [r["recall"]    for r in product_results], w,
           label="Recall@5",    color=COLORS["bar2"], alpha=.9)
    ax.set_xticks(x); ax.set_xticklabels(labels, color=COLORS["muted"], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", color=COLORS["muted"])
    style_ax(ax, "Precision & Recall @ K=5\n(Product-Based)")
    ax.legend(facecolor=COLORS["bg"], edgecolor=COLORS["grid"],
              labelcolor=COLORS["muted"], fontsize=8)

    # ── Chart 2: Average similarity scores ───────────────────────
    ax = axes[1]
    all_queries = [r["product_id"] for r in product_results] + [r["query"][:15]+"…" for r in kw_results]
    all_sim     = [r["avg_similarity"] for r in product_results] + [r["avg_similarity"] for r in kw_results]
    colors_bar  = [COLORS["bar1"]]*len(product_results) + [COLORS["bar3"]]*len(kw_results)
    bars = ax.bar(range(len(all_queries)), all_sim, color=colors_bar, alpha=.9)
    ax.set_xticks(range(len(all_queries)))
    ax.set_xticklabels(all_queries, rotation=35, ha="right", color=COLORS["muted"], fontsize=7)
    ax.set_ylabel("Avg Similarity Score (%)", color=COLORS["muted"])
    style_ax(ax, "Average Similarity Scores")
    p1 = mpatches.Patch(color=COLORS["bar1"], label="Product-Based")
    p2 = mpatches.Patch(color=COLORS["bar3"], label="Keyword Search")
    ax.legend(handles=[p1, p2], facecolor=COLORS["bg"],
              edgecolor=COLORS["grid"], labelcolor=COLORS["muted"], fontsize=8)
    for bar, val in zip(bars, all_sim):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .5,
                f"{val:.1f}", ha="center", va="bottom",
                color=COLORS["text"], fontsize=7)

    # ── Chart 3: Keyword search P & R ────────────────────────────
    ax = axes[2]
    kw_labels = [r["query"][:18]+"…" if len(r["query"]) > 18 else r["query"] for r in kw_results]
    x = np.arange(len(kw_labels))
    ax.bar(x - w/2, [r["precision"] for r in kw_results], w,
           label="Precision@5", color=COLORS["bar1"], alpha=.9)
    ax.bar(x + w/2, [r["recall"]    for r in kw_results], w,
           label="Recall@5",    color=COLORS["bar2"], alpha=.9)
    ax.set_xticks(x); ax.set_xticklabels(kw_labels, rotation=25, ha="right",
                                          color=COLORS["muted"], fontsize=7.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", color=COLORS["muted"])
    style_ax(ax, "Precision & Recall @ K=5\n(Keyword Search)")
    ax.legend(facecolor=COLORS["bg"], edgecolor=COLORS["grid"],
              labelcolor=COLORS["muted"], fontsize=8)

    plt.suptitle(
        "Content-Based Recommendation System — Evaluation Results\n"
        "Arun K (730923104018) | Excel Engineering College",
        color=COLORS["text"], fontsize=12, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    out_path = os.path.join(OUTPUT_DIR, "evaluation_results.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  [INFO] Evaluation chart saved → {out_path}\n")


if __name__ == "__main__":
    engine = RecommendationEngine(DATA_PATH)
    evaluate(engine)
