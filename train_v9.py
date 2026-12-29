
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Loading datasets...")

# --------------------------------------------------
# 1. LOAD AND CLEAN DATASETS
# --------------------------------------------------

data = pd.read_csv("dataset/cleaned_reviews.csv")
extra = pd.read_csv("extra_reviews.csv")
short_reviews = pd.read_csv("extra_reviews_v7.csv")
v9_reviews = pd.read_csv("extra_reviews_v9.csv")

columns = ["Review Text", "Sentiment"]
datasets = [data, extra, short_reviews, v9_reviews]

valid_labels = {"Positive", "Neutral", "Negative"}

for df in datasets:
    df.dropna(subset=columns, inplace=True)
    df["Review Text"] = df["Review Text"].astype(str).str.strip()
    df["Sentiment"] = df["Sentiment"].astype(str).str.strip()

    df.drop(df[df["Review Text"] == ""].index, inplace=True)

    if not set(df["Sentiment"].unique()).issubset(valid_labels):
        raise ValueError("Unexpected sentiment labels found.")

if v9_reviews["Review Text"].duplicated().any():
    raise ValueError("Duplicate reviews found in V9 dataset.")

print("\nDataset information")
print("------------------------------")
print("Original reviews:", len(data))
print("Extra reviews:", len(extra))
print("V7 short reviews:", len(short_reviews))
print("V9 new reviews:", len(v9_reviews))

# --------------------------------------------------
# 2. ORIGINAL TRAIN AND TEST SPLIT
# --------------------------------------------------

X = data["Review Text"]
y = data["Sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Validation split
X_subtrain, X_validation, y_subtrain, y_validation = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Additional examples are used only for training
additional_reviews = pd.concat(
    [extra, short_reviews, v9_reviews],
    ignore_index=True
)

X_subtrain = pd.concat(
    [X_subtrain, additional_reviews["Review Text"]],
    ignore_index=True
)

y_subtrain = pd.concat(
    [y_subtrain, additional_reviews["Sentiment"]],
    ignore_index=True
)

# --------------------------------------------------
# 3. CREATE TF-IDF + LINEAR SVM MODEL
# --------------------------------------------------

def create_model(C, class_weight):

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=20000,
        stop_words=None,
        min_df=2,
        sublinear_tf=True
    )

    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=15000,
        min_df=2,
        sublinear_tf=True
    )

    features = FeatureUnion([
        ("word", word_vectorizer),
        ("char", char_vectorizer)
    ])

    model = Pipeline([
        ("features", features),
        ("classifier", LinearSVC(
            C=C,
            class_weight=class_weight,
            max_iter=5000,
            random_state=42
        ))
    ])

    return model

# --------------------------------------------------
# 4. CONFIGURATION EXPERIMENTS
# --------------------------------------------------

configurations = [
    {
        "name": "Balanced C=0.5",
        "C": 0.5,
        "weights": "balanced"
    },
    {
        "name": "Balanced C=1.0",
        "C": 1.0,
        "weights": "balanced"
    },
    {
        "name": "Custom weights C=0.5",
        "C": 0.5,
        "weights": {
            "Negative": 1.5,
            "Neutral": 2.0,
            "Positive": 1.0
        }
    },
    {
        "name": "Custom weights C=1.0",
        "C": 1.0,
        "weights": {
            "Negative": 1.5,
            "Neutral": 2.0,
            "Positive": 1.0
        }
    }
]

print("\nV9 MODEL EXPERIMENTS")
print("=" * 55)

best_score = -1
best_config = None

for config in configurations:

    print("\nTesting:", config["name"])

    candidate = create_model(
        config["C"],
        config["weights"]
    )

    candidate.fit(X_subtrain, y_subtrain)

    validation_predictions = candidate.predict(X_validation)

    score = f1_score(
        y_validation,
        validation_predictions,
        average="macro"
    )

    print("Validation Macro F1:", round(score, 4))

    if score > best_score:
        best_score = score
        best_config = config

print("\nSELECTED CONFIGURATION")
print("------------------------------")
print("Name:", best_config["name"])
print("Validation Macro F1:", round(best_score, 4))

# --------------------------------------------------
# 5. TRAIN FINAL V9 MODEL
# --------------------------------------------------

print("\nTraining final V9 model...")

X_final_train = pd.concat(
    [X_train, additional_reviews["Review Text"]],
    ignore_index=True
)

y_final_train = pd.concat(
    [y_train, additional_reviews["Sentiment"]],
    ignore_index=True
)

final_model = create_model(
    best_config["C"],
    best_config["weights"]
)

final_model.fit(X_final_train, y_final_train)

# --------------------------------------------------
# 6. EVALUATE V9 ON UNTOUCHED TEST DATA
# --------------------------------------------------

print("\nV9 FINAL MODEL EVALUATION")
print("=" * 55)

v9_predictions = final_model.predict(X_test)

v9_accuracy = accuracy_score(y_test, v9_predictions)

v9_macro_f1 = f1_score(
    y_test,
    v9_predictions,
    average="macro"
)

print("V9 Accuracy:", round(v9_accuracy * 100, 2), "%")
print("V9 Macro F1:", round(v9_macro_f1, 4))

print("\nV9 Classification Report")

print(classification_report(
    y_test,
    v9_predictions,
    labels=["Negative", "Neutral", "Positive"],
    zero_division=0
))

print("V9 Confusion Matrix")

print(confusion_matrix(
    y_test,
    v9_predictions,
    labels=["Negative", "Neutral", "Positive"]
))

# --------------------------------------------------
# 7. COMPARE V7 AND V9 ON THE SAME TEST SET
# --------------------------------------------------

print("\nV7 VS V9 COMPARISON")
print("=" * 55)

v7_model = joblib.load("models/sentiment_model_v7.pkl")

v7_predictions = v7_model.predict(X_test)

v7_accuracy = accuracy_score(y_test, v7_predictions)

v7_macro_f1 = f1_score(
    y_test,
    v7_predictions,
    average="macro"
)

comparison = pd.DataFrame({
    "Metric": ["Accuracy (%)", "Macro F1"],
    "V7": [
        round(v7_accuracy * 100, 2),
        round(v7_macro_f1, 4)
    ],
    "V9": [
        round(v9_accuracy * 100, 2),
        round(v9_macro_f1, 4)
    ]
})

print(comparison.to_string(index=False))

# --------------------------------------------------
# 8. SAVE V9 SEPARATELY
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(
    final_model,
    "models/sentiment_model_v9.pkl"
)

print("\nV9 model saved successfully!")
print("V6 and V7 models remain unchanged.")

# --------------------------------------------------
# 9. TEST DIFFERENT SENTENCE STRUCTURES
# --------------------------------------------------

print("\nV9 SAMPLE PREDICTIONS")
print("=" * 55)

test_reviews = [
    "The product quality is good",
    "The product is not good",
    "The product is not bad",
    "I expected better, but I am disappointed",
    "The quality is good, but delivery is poor",
    "I love this product",
    "The product is neither good nor bad",
    "I would not recommend this product",
    "The product is excellent and delivery was fast",
    "The product is average and performs as expected",
    "The quality is not excellent but acceptable",
    "Although the quality is good, I would not buy it again"
]

for review in test_reviews:
    prediction = final_model.predict([review])[0]

    print("\nReview:", review)
    print("Prediction:", prediction)
