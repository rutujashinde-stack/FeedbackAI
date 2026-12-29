
from flask import Flask, render_template, request, redirect, url_for, session
import joblib
import os
import re
import psycopg
from dotenv import load_dotenv
from pathlib import Path

app = Flask(__name__)

# Session configuration
app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "feedbackai-local-session-key"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model_v9.pkl"
ENV_PATH = BASE_DIR / ".env"

load_dotenv(ENV_PATH)
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing. Check your .env file.")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
print("FeedbackAI V9 model loaded successfully!")


def get_db_connection():
    return psycopg.connect(DATABASE_URL)


def save_feedback(review, sentiment):
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """INSERT INTO feedback_history (review, sentiment)
                   VALUES (%s, %s)""",
                (review, sentiment)
            )


def get_feedback_history():
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    review AS "Review",
                    sentiment AS "Sentiment",
                    TO_CHAR(
                        created_at AT TIME ZONE 'Asia/Kolkata',
                        'DD-MM-YYYY HH12:MI AM'
                    ) AS "Date"
                FROM feedback_history
                ORDER BY created_at DESC, id DESC
                LIMIT 10
                """
            )
            records = cur.fetchall()

            return [
                {
                    "Review": row[0],
                    "Sentiment": row[1],
                    "Date": row[2]
                }
                for row in records
            ]


def get_dashboard_statistics():
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT sentiment, COUNT(*)
                FROM feedback_history
                GROUP BY sentiment
                """
            )
            counts = dict(cur.fetchall())

    positive = int(counts.get("Positive", 0))
    neutral = int(counts.get("Neutral", 0))
    negative = int(counts.get("Negative", 0))
    total = positive + neutral + negative

    positive_percent = round((positive / total) * 100, 1) if total else 0
    neutral_percent = round((neutral / total) * 100, 1) if total else 0
    negative_percent = round((negative / total) * 100, 1) if total else 0

    return {
        "total": total,
        "positive": positive,
        "neutral": neutral,
        "negative": negative,
        "positive_percent": positive_percent,
        "neutral_percent": neutral_percent,
        "negative_percent": negative_percent
    }


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        review = request.form.get("review", "").strip()

        if not review:
            session["feedback_result"] = {
                "sentiment": None,
                "review": review,
                "error": "Please enter a customer review."
            }

        elif len(review) > 2000:
            session["feedback_result"] = {
                "sentiment": None,
                "review": review,
                "error": "Review cannot exceed 2000 characters."
            }

        elif not re.search(r"[A-Za-z]", review):
            session["feedback_result"] = {
                "sentiment": None,
                "review": review,
                "error": "Invalid input. Please enter a customer review using letters."
            }

        else:
            try:
                sentiment = model.predict([review])[0]
                save_feedback(review, sentiment)

                session["feedback_result"] = {
                    "sentiment": sentiment,
                    "review": review,
                    "error": None
                }

            except Exception as e:
                print("Feedback processing error:", e)

                session["feedback_result"] = {
                    "sentiment": None,
                    "review": review,
                    "error": "Unable to save or analyze this review. Please try again."
                }

        # Redirect after POST to prevent duplicate form submission
        return redirect(url_for("home"))

    # Read and clear the one-time result after redirect
    result = session.pop("feedback_result", {})

    sentiment = result.get("sentiment")
    review = result.get("review", "")
    error = result.get("error")

    try:
        stats = get_dashboard_statistics()
        history = get_feedback_history()

    except Exception as e:
        print("Database error:", e)

        stats = {
            "total": 0,
            "positive": 0,
            "neutral": 0,
            "negative": 0,
            "positive_percent": 0,
            "neutral_percent": 0,
            "negative_percent": 0
        }

        history = []

        if not error:
            error = "Unable to load feedback history. Please try again later."

    return render_template(
        "index.html",
        sentiment=sentiment,
        review=review,
        error=error,
        history=history,
        **stats
    )


if __name__ == "__main__":
    app.run(debug=True)
