
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os
from datetime import datetime

app = Flask(__name__)

# ---------------------------------------
# 1. Load V6 trained model and dataset
# ---------------------------------------

MODEL_PATH = "models/sentiment_model_v6.pkl"
DATASET_PATH = "dataset/cleaned_reviews.csv"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

data = pd.read_csv(DATASET_PATH)

print("FeedbackAI V6 model loaded successfully!")


# ---------------------------------------
# 2. Feedback history configuration
# ---------------------------------------

HISTORY_FILE = "feedback_history.csv"


def get_feedback_history():

    if os.path.exists(HISTORY_FILE):

        try:
            history_data = pd.read_csv(HISTORY_FILE)

            if not history_data.empty:
                return history_data.tail(10).iloc[::-1].to_dict(
                    orient="records"
                )

        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return []

    return []


# ---------------------------------------
# 3. Dashboard route
# ---------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    sentiment = None
    review = ""
    error = None

    # Dataset statistics
    counts = data["Sentiment"].value_counts()

    positive = int(counts.get("Positive", 0))
    neutral = int(counts.get("Neutral", 0))
    negative = int(counts.get("Negative", 0))

    total = len(data)

    positive_percent = round(
        (positive / total) * 100, 1
    ) if total else 0

    neutral_percent = round(
        (neutral / total) * 100, 1
    ) if total else 0

    negative_percent = round(
        (negative / total) * 100, 1
    ) if total else 0

    # ---------------------------------------
    # 4. Analyze submitted customer review
    # ---------------------------------------

    if request.method == "POST":

        review = request.form.get("review", "").strip()

        if not review:

            error = "Please enter a customer review."

        elif len(review) > 2000:

            error = "Review cannot exceed 2000 characters."

        else:

            try:

                sentiment = model.predict([review])[0]

                # Save feedback history
                new_record = pd.DataFrame([{
                    "Review": review,
                    "Sentiment": sentiment,
                    "Date": datetime.now().strftime(
                        "%d-%m-%Y %I:%M %p"
                    )
                }])

                new_record.to_csv(
                    HISTORY_FILE,
                    mode="a",
                    index=False,
                    header=not os.path.exists(HISTORY_FILE)
                )

            except Exception as e:

                print("Prediction error:", e)
                error = "Unable to analyze this review. Please try again."

    # ---------------------------------------
    # 5. Load latest feedback history
    # ---------------------------------------

    history = get_feedback_history()

    # ---------------------------------------
    # 6. Render dashboard
    # ---------------------------------------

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


# ---------------------------------------
# 7. Run Flask application
# ---------------------------------------

if __name__ == "__main__":

    app.run(debug=True)
