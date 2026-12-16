
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os
import re
from datetime import datetime

app = Flask(__name__)

# File paths
MODEL_PATH = "models/sentiment_model_v6.pkl"
DATASET_PATH = "dataset/cleaned_reviews.csv"
HISTORY_FILE = "feedback_history.csv"

# Load trained model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

# Load dataset
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dataset file not found: {DATASET_PATH}")

data = pd.read_csv(DATASET_PATH)

print("FeedbackAI V6 model loaded successfully!")


def get_feedback_history():
    """Return the latest 10 feedback records."""

    if os.path.exists(HISTORY_FILE):
        try:
            history_data = pd.read_csv(HISTORY_FILE)

            if not history_data.empty:
                return (
                    history_data.tail(10)
                    .iloc[::-1]
                    .to_dict(orient="records")
                )

        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return []

    return []


@app.route("/", methods=["GET", "POST"])
def home():

    sentiment = None
    review = ""
    error = None

    # Dashboard statistics
    counts = data["Sentiment"].value_counts()

    positive = int(counts.get("Positive", 0))
    neutral = int(counts.get("Neutral", 0))
    negative = int(counts.get("Negative", 0))

    total = len(data)

    positive_percent = round((positive / total) * 100, 1) if total else 0
    neutral_percent = round((neutral / total) * 100, 1) if total else 0
    negative_percent = round((negative / total) * 100, 1) if total else 0

    if request.method == "POST":

        review = request.form.get("review", "").strip()

        # Input validation
        if not review:
            error = "Please enter a customer review."

        elif len(review) > 2000:
            error = "Review cannot exceed 2000 characters."

        elif not re.search(r"[A-Za-z]", review):
            error = "Invalid input. Please enter a customer review using letters."

        else:
            try:
                # Predict sentiment
                sentiment = model.predict([review])[0]

                # Save only valid predictions
                new_record = pd.DataFrame([{
                    "Review": review,
                    "Sentiment": sentiment,
                    "Date": datetime.now().strftime("%d-%m-%Y %I:%M %p")
                }])

                new_record.to_csv(
                    HISTORY_FILE,
                    mode="a",
                    index=False,
                    header=not os.path.exists(HISTORY_FILE)
                )

            except Exception as e:
                print("Prediction error:", e)
                sentiment = None
                error = "Unable to analyze this review. Please try again."

    history = get_feedback_history()

    return render_template(
        "index.html",
        sentiment=sentiment,
        review=review,
        error=error,
        total=total,
        positive=positive,
        neutral=neutral,
        negative=negative,
        positive_percent=positive_percent,
        neutral_percent=neutral_percent,
        negative_percent=negative_percent,
        history=history
    )


if __name__ == "__main__":
    app.run(debug=True)
