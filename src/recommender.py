"""
Content-Based + Hybrid Recommendation Engine
Author: Arun K (730923104018)
Institution: Excel Engineering College (Autonomous), Komarapalayam
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re, json, os, time

# ─────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded {len(df)} products.")
    return df


# ─────────────────────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    if pd.isna(text): return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset="product_id").reset_index(drop=True)
    print(f"[INFO] Removed {before - len(df)} duplicates.")
    fill_cols = ["description", "keywords", "category", "brand", "specifications"]
    for col in fill_cols:
        df[col] = df[col].fillna("")
    df["clean_description"] = df["description"].apply(clean_text)
    df["clean_keywords"]    = df["keywords"].apply(clean_text)
    df["clean_category"]    = df["category"].apply(clean_text)
    df["clean_brand"]       = df["brand"].apply(clean_text)
    df["clean_name"]        = df["product_name"].apply(clean_text)
    df["clean_specs"]       = df["specifications"].apply(clean_text)
    df["metadata"] = (
        df["clean_name"] + " " +
        df["clean_category"] + " " +
        df["clean_brand"] + " " +
        df["clean_keywords"] + " " + df["clean_keywords"] + " " +
        df["clean_description"] + " " + df["clean_description"] + " " +
        df["clean_specs"]
    )
    print("[INFO] Preprocessing complete.")
    return df


# ─────────────────────────────────────────────────────────────
# 3. TF-IDF FEATURE EXTRACTION
# ─────────────────────────────────────────────────────────────

def build_tfidf_matrix(df: pd.DataFrame):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)
    tfidf_matrix = vectorizer.fit_transform(df["metadata"])
    print(f"[INFO] TF-IDF matrix: {tfidf_matrix.shape}")
    return vectorizer, tfidf_matrix


def compute_similarity(tfidf_matrix) -> np.ndarray:
    sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    print(f"[INFO] Similarity matrix: {sim.shape}")
    return sim


# ─────────────────────────────────────────────────────────────
# 4. INTERACTION STORE (for Collaborative Filtering)
# ─────────────────────────────────────────────────────────────

class InteractionStore:
    """
    Persists user-product interactions to JSON.
    Structure: { "user_id": { "product_id": [timestamp, ...] } }
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self._data = self._load()

    def _load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath) as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save(self):
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        with open(self.filepath, "w") as f:
            json.dump(self._data, f)

    def log(self, user_id: str, product_id: str):
        if user_id not in self._data:
            self._data[user_id] = {}
        if product_id not in self._data[user_id]:
            self._data[user_id][product_id] = []
        self._data[user_id][product_id].append(int(time.time()))
        self._save()

    def get_user_interactions(self, user_id: str) -> list:
        return list(self._data.get(user_id, {}).keys())

    def get_all_interactions(self) -> dict:
        return self._data

    def get_product_view_counts(self) -> dict:
        counts = {}
        for user_data in self._data.values():
            for pid, ts_list in user_data.items():
                counts[pid] = counts.get(pid, 0) + len(ts_list)
        return counts

    def get_interaction_timeline(self) -> list:
        """Returns list of (date_str, count) tuples for last 14 days."""
        from datetime import datetime, timedelta
        today = datetime.now().date()
        days = [(today - timedelta(days=i)).isoformat() for i in range(13, -1, -1)]
        day_counts = {d: 0 for d in days}
        for user_data in self._data.values():
            for pid, ts_list in user_data.items():
                for ts in ts_list:
                    d = datetime.fromtimestamp(ts).date().isoformat()
                    if d in day_counts:
                        day_counts[d] += 1
        return [{"date": d, "count": day_counts[d]} for d in days]

    def get_item_collab_scores(self, product_id: str, all_product_ids: list) -> np.ndarray:
        """
        Item-item collaborative score: for each other product, how often
        was it viewed by users who also viewed `product_id`?
        """
        pid_to_idx = {pid: i for i, pid in enumerate(all_product_ids)}
        scores = np.zeros(len(all_product_ids))
        users_who_viewed = [uid for uid, udata in self._data.items() if product_id in udata]
        if not users_who_viewed:
            return scores
        for uid in users_who_viewed:
            for other_pid in self._data[uid]:
                if other_pid != product_id and other_pid in pid_to_idx:
                    scores[pid_to_idx[other_pid]] += 1
        return scores

    def get_stats(self) -> dict:
        total_users = len(self._data)
        total_interactions = sum(
            sum(len(ts_list) for ts_list in udata.values())
            for udata in self._data.values()
        )
        return {"total_users_active": total_users, "total_interactions": total_interactions}


# ─────────────────────────────────────────────────────────────
# 5. RECOMMENDATION GENERATION
# ─────────────────────────────────────────────────────────────

def get_recommendations(product_id, df, sim_matrix, top_n=5) -> pd.DataFrame:
    idx_series = df.index[df["product_id"] == product_id]
    if idx_series.empty:
        return pd.DataFrame()
    idx = idx_series[0]
    sim_scores = sorted(enumerate(sim_matrix[idx]), key=lambda x: x[1], reverse=True)
    sim_scores = [(i, s) for i, s in sim_scores if i != idx][:top_n]
    indices = [i for i, _ in sim_scores]
    scores  = [round(s * 100, 2) for _, s in sim_scores]
    result = df.loc[indices, ["product_id", "product_name", "category", "brand", "rating", "price"]].copy()
    result["similarity_score"] = scores
    result["rec_type"] = "content"
    return result.reset_index(drop=True)


def recommend_by_keyword(query, df, vectorizer, tfidf_matrix, top_n=5) -> pd.DataFrame:
    query_vec  = vectorizer.transform([clean_text(query)])
    sim_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    top_idx    = sim_scores.argsort()[::-1][:top_n]
    result = df.loc[top_idx, ["product_id", "product_name", "category", "brand", "rating", "price"]].copy()
    result["similarity_score"] = [round(sim_scores[i] * 100, 2) for i in top_idx]
    return result[result["similarity_score"] > 0].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# 6. FULL PIPELINE ENGINE
# ─────────────────────────────────────────────────────────────

class RecommendationEngine:

    def __init__(self, data_path: str):
        raw_df               = load_data(data_path)
        self.df              = preprocess(raw_df)
        self.vectorizer, self.tfidf_matrix = build_tfidf_matrix(self.df)
        self.sim_matrix      = compute_similarity(self.tfidf_matrix)
        # Interaction store for collaborative filtering
        interactions_path = os.path.join(os.path.dirname(data_path), "interactions.json")
        self.interactions = InteractionStore(interactions_path)
        print("[INFO] Recommendation Engine ready.\n")

    # ── Content-Based ──────────────────────────────────────────

    def recommend_by_product(self, product_id: str, top_n: int = 5) -> pd.DataFrame:
        return get_recommendations(product_id, self.df, self.sim_matrix, top_n)

    def recommend_by_query(self, query: str, top_n: int = 5) -> pd.DataFrame:
        return recommend_by_keyword(query, self.df, self.vectorizer, self.tfidf_matrix, top_n)

    # ── Hybrid (Content + Collaborative) ──────────────────────

    def recommend_hybrid(self, product_id: str, user_id: str = None, top_n: int = 6, alpha: float = 0.65) -> pd.DataFrame:
        """
        Hybrid = alpha * content_score + (1-alpha) * collaborative_score
        alpha: weight for content-based (0-1). Higher = more content-driven.
        """
        idx_s = self.df.index[self.df["product_id"] == product_id]
        if idx_s.empty:
            return pd.DataFrame()
        idx = idx_s[0]

        # Content scores
        content_scores = self.sim_matrix[idx].copy()
        content_scores[idx] = 0  # exclude self

        # Item-item collaborative from global interactions
        all_pids   = self.df["product_id"].tolist()
        item_collab = self.interactions.get_item_collab_scores(product_id, all_pids)

        # User-history collaborative boost
        user_boost = np.zeros(len(self.df))
        if user_id:
            history = self.interactions.get_user_interactions(user_id)
            for hist_pid in history:
                if hist_pid == product_id:
                    continue
                h_idx_s = self.df.index[self.df["product_id"] == hist_pid]
                if not h_idx_s.empty:
                    user_boost += self.sim_matrix[h_idx_s[0]]
            if user_boost.max() > 0:
                user_boost /= user_boost.max()

        # Combine collaborative signals
        collab = item_collab + user_boost
        if collab.max() > 0:
            collab = collab / collab.max()
            hybrid = alpha * content_scores + (1 - alpha) * collab
        else:
            hybrid = content_scores

        hybrid[idx] = 0
        top_indices = hybrid.argsort()[::-1][:top_n]

        result = self.df.loc[top_indices, ["product_id", "product_name", "category", "brand", "rating", "price"]].copy()
        result["similarity_score"] = [round(hybrid[i] * 100, 2) for i in top_indices]
        result["content_score"]    = [round(content_scores[i] * 100, 2) for i in top_indices]
        result["collab_score"]     = [round(collab[i] * 100, 2) for i in top_indices]
        result["rec_type"] = ["hybrid" if collab[i] > 0 else "content" for i in top_indices]
        return result.reset_index(drop=True)

    # ── Data Helpers ───────────────────────────────────────────

    def get_all_products(self) -> pd.DataFrame:
        return self.df[["product_id", "product_name", "category", "brand", "rating", "price"]]

    def get_product_details(self, product_id: str) -> dict:
        row = self.df[self.df["product_id"] == product_id]
        if row.empty: return {}
        return row.iloc[0].to_dict()

    def get_categories(self) -> list:
        return sorted(self.df["category"].unique().tolist())

    def get_products_by_category(self, category: str) -> pd.DataFrame:
        sub = self.df[self.df["category"].str.lower() == category.lower()]
        return sub[["product_id", "product_name", "category", "brand", "rating", "price"]]

    def get_autocomplete(self, query: str, limit: int = 8) -> list:
        q = query.lower().strip()
        if len(q) < 2: return []
        matches = self.df[
            self.df["product_name"].str.lower().str.contains(q, na=False) |
            self.df["keywords"].str.lower().str.contains(q, na=False) |
            self.df["category"].str.lower().str.contains(q, na=False)
        ]
        results = []
        seen = set()
        for _, row in matches.head(limit).iterrows():
            if row["product_name"] not in seen:
                seen.add(row["product_name"])
                results.append({
                    "product_id": row["product_id"],
                    "product_name": row["product_name"],
                    "category": row["category"],
                    "price": row["price"],
                    "rating": row["rating"],
                })
        return results

    def get_admin_stats(self) -> dict:
        cat_counts = self.df["category"].value_counts().to_dict()
        top_rated  = self.df.nlargest(5, "rating")[["product_id","product_name","rating","category"]].to_dict(orient="records")
        price_bins = pd.cut(self.df["price"], bins=5, precision=0)
        price_dist = price_bins.value_counts().sort_index()
        price_distribution = [{"range": str(k), "count": int(v)} for k, v in price_dist.items()]
        interaction_stats = self.interactions.get_stats()
        view_counts = self.interactions.get_product_view_counts()
        top_viewed_ids = sorted(view_counts, key=view_counts.get, reverse=True)[:5]
        top_viewed = []
        for pid in top_viewed_ids:
            row = self.df[self.df["product_id"] == pid]
            if not row.empty:
                top_viewed.append({
                    "product_name": row.iloc[0]["product_name"],
                    "views": view_counts[pid],
                    "category": row.iloc[0]["category"]
                })
        avg_rating_by_cat = self.df.groupby("category")["rating"].mean().round(2).to_dict()
        timeline = self.interactions.get_interaction_timeline()
        return {
            "total_products": len(self.df),
            "total_categories": len(cat_counts),
            "category_counts": cat_counts,
            "top_rated": top_rated,
            "price_distribution": price_distribution,
            "top_viewed": top_viewed,
            "avg_rating_by_category": avg_rating_by_cat,
            "interaction_timeline": timeline,
            **interaction_stats,
        }
