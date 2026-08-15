
import os
import json
from functools import wraps
 
from flask import Flask, request, jsonify, session
from flask_cors import CORS
import joblib
import pymysql
from werkzeug.security import check_password_hash, generate_password_hash
 
from feature_extractor import extract_features
 
# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
 
DB_HOST = "localhost"
DB_USER = "root"
DB_PASSWORD = "Shaunak@2001"
DB_NAME = "codeaid"
 
# Set this via an environment variable in production. A hardcoded fallback
# is fine for local dev only.
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-change-me")
 
# Origin(s) of the page(s) that will call this API (login.html / dashboard.html).
# Update this if you serve the frontend from somewhere other than a local
# static server on port 5500. Credentialed CORS cannot use "*".
FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN", "http://127.0.0.1:5500")
 
app = Flask(__name__)
app.secret_key = SECRET_KEY
 
# SameSite=Lax works for two localhost ports since they're same-site.
# Flip SESSION_COOKIE_SECURE to True once you're serving over HTTPS.
app.config.update(
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=False,
)
 
CORS(app, supports_credentials=True, origins=[FRONTEND_ORIGIN])
 
# Load trained model
model = joblib.load("codeaid_complexity_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")
 
 
# ---------------------------------------------------------------------------
# DB helper
# ---------------------------------------------------------------------------
 
def get_db():
    return pymysql.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )
 
 
def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return jsonify({"error": "Not authenticated"}), 401
        return fn(*args, **kwargs)
    return wrapper
 
 
# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
 
@app.route("/")
def home():
    return jsonify({
        "message": "CodeIQ Next Gen API is running",
        "status": "success"
    })
 
 
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": True
    })
 
 
@app.route("/signup", methods=["POST"])
def signup():
    data = request.get_json() or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""

    if not username or not password:
        return jsonify({"error": "Username and password are required"}), 400
    if len(username) < 3 or len(username) > 80:
        return jsonify({"error": "Username must be 3–80 characters"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400

    password_hash = generate_password_hash(password)

    conn = get_db()
    try:
        with conn.cursor() as cur:
            try:
                cur.execute(
                    "INSERT INTO users (username, password_hash) VALUES (%s, %s)",
                    (username, password_hash)
                )
                conn.commit()
                user_id = cur.lastrowid
            except pymysql.err.IntegrityError:
                return jsonify({"error": "Username already taken"}), 409
    finally:
        conn.close()

    session["user_id"] = user_id
    session["username"] = username
    return jsonify({"success": True, "username": username})


@app.route("/login", methods=["POST"])
def login():
    data = request.get_json() or {}
    username = data.get("username")
    password = data.get("password")
 
    if not username or not password:
        return jsonify({"error": "Username and password are required"}), 400
 
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT id, username, password_hash FROM users WHERE username = %s",
                (username,)
            )
            user = cur.fetchone()
    finally:
        conn.close()
 
    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid username or password"}), 401
 
    session["user_id"] = user["id"]
    session["username"] = user["username"]
 
    return jsonify({"success": True, "username": user["username"]})
 
 
@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"success": True})
 
 
@app.route("/me", methods=["GET"])
def me():
    if "user_id" not in session:
        return jsonify({"authenticated": False}), 401
    return jsonify({"authenticated": True, "username": session["username"]})
 
 
@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        data = request.get_json()
 
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
 
        code = data.get("code")
 
        if not code:
            return jsonify({"error": "Please provide Python code"}), 400
 
        # Extract features
        features = extract_features(code)
        features = features[feature_columns]
 
        prediction = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = float(max(probabilities))
        feature_dict = features.iloc[0].to_dict()
 
        # Save to history for the logged-in user
        conn = get_db()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO scan_history
                       (user_id, code, complexity, confidence, features)
                       VALUES (%s, %s, %s, %s, %s)""",
                    (
                        session["user_id"],
                        code,
                        str(prediction),
                        confidence,
                        json.dumps(feature_dict, default=str),
                    )
                )
            conn.commit()
        finally:
            conn.close()
 
        return jsonify({
            "success": True,
            "complexity": prediction,
            "confidence": round(confidence, 4),
            "features": feature_dict
        })
 
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500
 
 
@app.route("/history", methods=["GET"])
@login_required
def history():
    limit = min(int(request.args.get("limit", 50)), 200)
 
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, code, complexity, confidence, features, created_at
                   FROM scan_history
                   WHERE user_id = %s
                   ORDER BY created_at DESC
                   LIMIT %s""",
                (session["user_id"], limit)
            )
            rows = cur.fetchall()
    finally:
        conn.close()
 
    for row in rows:
        row["features"] = json.loads(row["features"])
        row["created_at"] = row["created_at"].isoformat()
 
    return jsonify({"success": True, "history": rows})
 
 
@app.route("/history/<int:scan_id>", methods=["DELETE"])
@login_required
def history_delete(scan_id):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM scan_history WHERE id = %s AND user_id = %s",
                (scan_id, session["user_id"])
            )
            deleted = cur.rowcount
        conn.commit()
    finally:
        conn.close()

    if not deleted:
        return jsonify({"error": "Not found"}), 404
    return jsonify({"success": True})


@app.route("/history/<int:scan_id>", methods=["GET"])
@login_required
def history_detail(scan_id):
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, code, complexity, confidence, features, created_at
                   FROM scan_history
                   WHERE id = %s AND user_id = %s""",
                (scan_id, session["user_id"])
            )
            row = cur.fetchone()
    finally:
        conn.close()
 
    if not row:
        return jsonify({"error": "Not found"}), 404
 
    row["features"] = json.loads(row["features"])
    row["created_at"] = row["created_at"].isoformat()
 
    return jsonify({"success": True, "scan": row})
 
 
if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
 