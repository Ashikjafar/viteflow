"""
Command-Line Demo for Content-Based Recommendation System
Author: Arun K (730923104018)
Excel Engineering College (Autonomous), Komarapalayam

Usage:
    python demo.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.recommender import RecommendationEngine

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║      CONTENT-BASED RECOMMENDATION SYSTEM USING PRODUCT METADATA  ║
║      Arun K (730923104018) | Excel Engineering College           ║
╚══════════════════════════════════════════════════════════════════╝
"""

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "products.csv")


def print_table(title: str, df, show_sim: bool = False):
    print(f"\n{'─'*65}")
    print(f"  {title}")
    print(f"{'─'*65}")
    if df.empty:
        print("  No results found.")
        return
    for _, row in df.iterrows():
        sim = f"  [{row['similarity_score']:.1f}% match]" if show_sim and "similarity_score" in row else ""
        print(f"  [{row['product_id']}] {row['product_name']}")
        print(f"       Category: {row['category']} | Brand: {row['brand']} | "
              f"₹{int(row['price']):,} | ★ {row['rating']}{sim}")
    print(f"{'─'*65}")


def run_demo(engine: RecommendationEngine):
    demos = [
        # (label, product_id or None, keyword_query or None)
        ("Gaming Laptop Pro X → Similar Products", "P001", None),
        ("Smartphone Ultra 12 → Similar Products", "P008", None),
        ("Keyword Search: 'wireless noise cancelling'", None, "wireless noise cancelling"),
        ("Keyword Search: 'fitness home workout'",     None, "fitness home workout"),
        ("Keyword Search: 'mechanical keyboard gaming'",None,"mechanical keyboard gaming"),
    ]

    for label, pid, query in demos:
        if pid:
            details = engine.get_product_details(pid)
            print(f"\n  Selected Product : {details['product_name']}")
            print(f"  Category        : {details['category']}")
            print(f"  Brand           : {details['brand']}")
            results = engine.recommend_by_product(pid, top_n=5)
            print_table(f"Top 5 Recommendations for: {label}", results, show_sim=True)
        else:
            results = engine.recommend_by_query(query, top_n=5)
            print_table(f"Search Query — {label}", results, show_sim=True)

    # Interactive mode
    print("\n" + "═"*65)
    print("  INTERACTIVE MODE — Type a product keyword to get recommendations")
    print("  (Type 'quit' to exit)")
    print("═"*65)
    while True:
        try:
            query = input("\n  Enter keyword: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue
        results = engine.recommend_by_query(query, top_n=5)
        print_table(f"Results for: '{query}'", results, show_sim=True)

    print("\n  Thank you for using SmartRec!\n")


if __name__ == "__main__":
    print(BANNER)
    engine = RecommendationEngine(DATA_PATH)
    run_demo(engine)
