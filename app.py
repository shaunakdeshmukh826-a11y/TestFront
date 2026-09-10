import os
import json
import time
from functools import wraps
 
from flask import Flask, request, jsonify, session
from flask_cors import CORS
import joblib
import pymysql
from werkzeug.security import check_password_hash, generate_password_hash
 
import requests

from feature_extractor import extract_features


# ---------------------------------------------------------------------------
# .env loader (no dependency)
# ---------------------------------------------------------------------------

def _load_env():
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
# Fallback: smaller, less-loaded model tried if the primary returns 503 / 429.
GEMINI_FALLBACK_MODEL = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-flash-lite-latest")


def _gemini_url(model):
    return f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _call_gemini(model, payload, api_key, timeout=20):
    """Single POST to Gemini. Returns (ok, http_status, body_dict_or_text)."""
    try:
        r = requests.post(
            _gemini_url(model), params={"key": api_key},
            json=payload, timeout=timeout,
        )
    except requests.exceptions.RequestException as e:
        return False, 0, str(e)
    try:
        return r.ok, r.status_code, r.json()
    except ValueError:
        return r.ok, r.status_code, r.text

EXPLAIN_PROMPT = """Explain what this Python code does in plain English so a beginner can understand. Write 3 to 6 short sentences in flowing prose (no bullet points, no markdown, no code). Focus on the purpose and the main steps.

```python
{code}
```"""

TITLE_PROMPT = """Give a short 3 to 5 word title describing what this Python code does. Return ONLY the title itself — no quotes, no punctuation at the end, no explanation, no code.

```python
{code}
```"""


def _generate_explanation(code, api_key):
    """Ask the primary model for a plain-English explanation. Returns str or None on failure."""
    if not api_key:
        return None
    payload = {
        "contents": [{"parts": [{"text": EXPLAIN_PROMPT.format(code=code)}]}],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 1200,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }
    # Try primary, then fallback (no aggressive retries so we don't slow /predict too much)
    for model in (GEMINI_MODEL, GEMINI_FALLBACK_MODEL):
        # 'lite' model doesn't accept thinkingConfig — drop it for that call
        p = payload if model == GEMINI_MODEL else {**payload, "generationConfig": {k: v for k, v in payload["generationConfig"].items() if k != "thinkingConfig"}}
        ok, _s, body = _call_gemini(model, p, api_key, timeout=15)
        if ok and isinstance(body, dict):
            try:
                return body["candidates"][0]["content"]["parts"][0]["text"].strip()
            except (KeyError, IndexError, TypeError):
                continue
    return None


def _generate_title(code, api_key):
    """Ask the lite model for a short title. Returns str or None on failure."""
    if not api_key:
        return None
    payload = {
        "contents": [{"parts": [{"text": TITLE_PROMPT.format(code=code)}]}],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 40,
        },
    }
    ok, _status, body = _call_gemini(GEMINI_FALLBACK_MODEL, payload, api_key, timeout=8)
    if not ok or not isinstance(body, dict):
        return None
    try:
        title = body["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (KeyError, IndexError, TypeError):
        return None
    # Sanitize: strip surrounding quotes / trailing punctuation / newlines / code fences
    title = title.strip().strip('"').strip("'").strip("`").strip()
    title = title.split("\n", 1)[0].strip()
    if title.endswith("."):
        title = title[:-1]
    if len(title) > 80:
        title = title[:80].rsplit(" ", 1)[0] + "…"
    return title or None
 
# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
 
DB_HOST ="localhost"
DB_USER = "root"
DB_PASSWORD = "Shaunak@2001"
DB_NAME = "codeaid"
 
# Set this via an environment variable in production. A hardcoded fallback
# is fine for local dev only.
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-change-me")
 
# Origin(s) of the page(s) that will call this API (login.html / dashboard.html).
# Update this if you serve the frontend from somewhere other than a local
# static server on port 5500. Credentialed CORS cannot use "*".
FRONTEND_ORIGIN = os.environ.get("FRONTEND_ORIGIN", "http://127.0.0.1:5501")
 
app = Flask(__name__)
CORS(
    app,
    supports_credentials=True,
    origins=["http://127.0.0.1:5501"]
)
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
 
        # Ask the AI for a title AND a plain-English explanation (both fall back to None on failure)
        api_key = os.environ.get("GEMINI_API_KEY")
        title = _generate_title(code, api_key)
        explanation = _generate_explanation(code, api_key)

        # Save to history for the logged-in user
        conn = get_db()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO scan_history
                       (user_id, code, complexity, confidence, features, title, explanation)
                       VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                    (
                        session["user_id"],
                        code,
                        str(prediction),
                        confidence,
                        json.dumps(feature_dict, default=str),
                        title,
                        explanation,
                    )
                )
            conn.commit()
        finally:
            conn.close()
 
        return jsonify({
            "success": True,
            "complexity": prediction,
            "confidence": round(confidence, 4),
            "features": feature_dict,
            "title": title,
            "explanation": explanation,
        })
 
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500
 
 
@app.route("/explain", methods=["POST"])
@login_required
def explain_route():
    data = request.get_json() or {}
    code = (data.get("code") or "").strip()
    if not code:
        return jsonify({"error": "Please provide Python code"}), 400

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        _load_env()  # re-read .env in case it was added after startup
        api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return jsonify({
            "success": False,
            "error": (
                "AI service not configured on the server. Please contact the administrator."
            )
        }), 500

    payload = {
        "contents": [{"parts": [{"text": EXPLAIN_PROMPT.format(code=code)}]}],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 1200,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    }

    # Try primary model with 2 retries (for transient 503/429), then fall back once.
    tries = [
        (GEMINI_MODEL, 0.0),
        (GEMINI_MODEL, 1.5),
        (GEMINI_FALLBACK_MODEL, 0.5),
    ]

    last_err = "Unknown error"
    last_status = 502
    for model, delay in tries:
        if delay:
            time.sleep(delay)

        # 'lite' fallback model doesn't accept thinkingConfig — drop it for that call
        p = payload if model == GEMINI_MODEL else {
            **payload,
            "generationConfig": {
                k: v for k, v in payload["generationConfig"].items() if k != "thinkingConfig"
            },
        }
        ok, status, body = _call_gemini(model, p, api_key)
        if ok:
            try:
                explanation = body["candidates"][0]["content"]["parts"][0]["text"].strip()
                return jsonify({
                    "success": True,
                    "explanation": explanation,
                })
            except (KeyError, IndexError, TypeError):
                last_err = "Unexpected response from the AI service."
                last_status = 502
                continue

        # Extract a readable error message
        if isinstance(body, dict):
            last_err = body.get("error", {}).get("message", "") or str(body)
        else:
            last_err = str(body) or f"HTTP {status}"
        last_status = status or 502

        # If it's NOT a transient overload/rate error, don't burn retries.
        if status not in (429, 500, 502, 503, 504, 0):
            break

    # All attempts failed — return the last error to the client.
    friendly = last_err
    if last_status in (429, 503):
        friendly = (
            "The AI service is temporarily overloaded. "
            "Please try again in 30-60 seconds."
        )
    return jsonify({"success": False, "error": friendly}), 502


@app.route("/history", methods=["GET"])
@login_required
def history():
    limit = min(int(request.args.get("limit", 50)), 200)
 
    conn = get_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, code, complexity, confidence, features, title, explanation, created_at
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
                """SELECT id, code, complexity, confidence, features, title, explanation, created_at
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
 

