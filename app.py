"""
SmartRec – Flask Web Application
Author: Arun K (730923104018)
Excel Engineering College (Autonomous), Komarapalayam
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from src.recommender import RecommendationEngine
from src.auth import login_user, register_user, ensure_admin_exists

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "smartrec-arun-k-2026-secret"

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "products.csv")
engine    = RecommendationEngine(DATA_PATH)
ensure_admin_exists()

# ── History helpers ─────────────────────────────────────────────
HISTORY_FILE = os.path.join(os.path.dirname(__file__), "data", "history.json")

def load_history() -> dict:
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE) as f: return json.load(f)
        except: pass
    return {}

def save_history(h: dict):
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    with open(HISTORY_FILE, "w") as f: json.dump(h, f)

def add_to_history(user_id: str, product_id: str):
    h = load_history()
    if user_id not in h: h[user_id] = []
    if product_id in h[user_id]: h[user_id].remove(product_id)
    h[user_id].insert(0, product_id)
    h[user_id] = h[user_id][:20]  # keep last 20
    save_history(h)

def get_history(user_id: str) -> list:
    return load_history().get(user_id, [])


# ── Auth Routes ─────────────────────────────────────────────────

@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("index"))
    if request.method == "POST":
        data = request.get_json(silent=True) or request.form
        result = login_user(data.get("username", ""), data.get("password", ""))
        if result["ok"]:
            u = result["user"]
            session["user_id"]  = u["user_id"]
            session["username"] = u["username"]
            session["is_admin"] = u.get("is_admin", False)
            if request.is_json:
                return jsonify({"ok": True, "username": u["username"], "is_admin": u.get("is_admin", False)})
            return redirect(url_for("index"))
        if request.is_json:
            return jsonify(result), 401
        return render_template("login.html", error=result["error"])
    return render_template("login.html")


@app.route("/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or request.form
    result = register_user(data.get("username", ""), data.get("password", ""))
    if result["ok"]:
        u = result["user"]
        session["user_id"]  = u["user_id"]
        session["username"] = u["username"]
        session["is_admin"] = False
        if request.is_json:
            return jsonify({"ok": True, "username": u["username"]})
        return redirect(url_for("index"))
    if request.is_json:
        return jsonify(result), 400
    return render_template("login.html", reg_error=result["error"])


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ── Main Page ───────────────────────────────────────────────────

@app.route("/")
def index():
    products   = engine.get_all_products().to_dict(orient="records")
    categories = engine.get_categories()
    user_history = []
    if session.get("user_id"):
        pids = get_history(session["user_id"])[:6]
        for pid in pids:
            d = engine.get_product_details(pid)
            if d: user_history.append(d)
    return render_template("index.html",
        products=products,
        categories=categories,
        user_history=user_history,
        username=session.get("username"),
        is_admin=session.get("is_admin", False)
    )


# ── Admin Dashboard ─────────────────────────────────────────────

@app.route("/admin")
def admin():
    if not session.get("is_admin"):
        return redirect(url_for("index"))
    stats = engine.get_admin_stats()
    return render_template("admin.html",
        stats=stats,
        username=session.get("username")
    )

@app.route("/api/admin/stats")
def api_admin_stats():
    if not session.get("is_admin"):
        return jsonify({"error": "Unauthorized"}), 403
    return jsonify(engine.get_admin_stats())


# ── Product APIs ────────────────────────────────────────────────

@app.route("/api/products")
def api_products():
    category = request.args.get("category", "")
    df = engine.get_products_by_category(category) if (category and category != "all") else engine.get_all_products()
    return jsonify(df.to_dict(orient="records"))


@app.route("/api/product/<product_id>")
def api_product_detail(product_id):
    details = engine.get_product_details(product_id)
    if not details: return jsonify({"error": "Not found"}), 404
    # Log interaction
    if session.get("user_id"):
        engine.interactions.log(session["user_id"], product_id)
        add_to_history(session["user_id"], product_id)
    return jsonify(details)


@app.route("/api/categories")
def api_categories():
    return jsonify(engine.get_categories())


# ── Recommendation APIs ─────────────────────────────────────────

@app.route("/api/recommend/product/<product_id>")
def api_recommend_product(product_id):
    top_n = int(request.args.get("n", 6))
    results = engine.recommend_by_product(product_id, top_n=top_n)
    details = engine.get_product_details(product_id)
    return jsonify({"query_product": details, "recommendations": results.to_dict(orient="records")})


@app.route("/api/recommend/hybrid/<product_id>")
def api_recommend_hybrid(product_id):
    top_n   = int(request.args.get("n", 6))
    user_id = session.get("user_id")
    results = engine.recommend_hybrid(product_id, user_id=user_id, top_n=top_n)
    details = engine.get_product_details(product_id)
    return jsonify({"query_product": details, "recommendations": results.to_dict(orient="records"), "mode": "hybrid"})


@app.route("/api/recommend/search")
def api_recommend_search():
    query = request.args.get("q", "")
    top_n = int(request.args.get("n", 12))
    if not query.strip(): return jsonify({"error": "Empty query"}), 400
    results = engine.recommend_by_query(query, top_n=top_n)
    return jsonify({"query": query, "recommendations": results.to_dict(orient="records")})


@app.route("/api/autocomplete")
def api_autocomplete():
    q = request.args.get("q", "")
    return jsonify(engine.get_autocomplete(q, limit=8))


# ── History APIs ────────────────────────────────────────────────

@app.route("/api/history")
def api_history():
    if not session.get("user_id"):
        return jsonify([])
    pids = get_history(session["user_id"])
    items = []
    for pid in pids[:8]:
        d = engine.get_product_details(pid)
        if d: items.append({"product_id": d["product_id"], "product_name": d["product_name"],
                             "category": d["category"], "price": d["price"], "rating": d["rating"]})
    return jsonify(items)


@app.route("/api/history/clear", methods=["POST"])
def api_history_clear():
    if not session.get("user_id"): return jsonify({"ok": False})
    h = load_history()
    h[session["user_id"]] = []
    save_history(h)
    return jsonify({"ok": True})


@app.route("/api/personalized")
def api_personalized():
    """Return personalized recommendations based on user history."""
    if not session.get("user_id"):
        return jsonify([])
    pids = get_history(session["user_id"])
    if not pids:
        return jsonify([])
    # Get hybrid recs for last viewed product
    results = engine.recommend_hybrid(pids[0], user_id=session["user_id"], top_n=6)
    return jsonify(results.to_dict(orient="records"))


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  SmartRec – Hybrid Recommendation System")
    print("  Arun K | Excel Engineering College")
    print("  Visit: http://127.0.0.1:5000")
    print("  Admin:  http://127.0.0.1:5000/admin  (admin/admin123)")
    print("="*60 + "\n")
    app.run(debug=True, port=5000)
