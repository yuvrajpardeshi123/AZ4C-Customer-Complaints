
"""Customer review classification and weekly complaint reporting."""

import csv
from pathlib import Path
from datetime import date, timedelta

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression


THEMES = (
    "late_delivery",
    "cold_food",
    "wrong_item",
    "rude_staff",
    "price",
    "app_issue",
    "other",
)

SENTIMENTS = ("positive", "negative", "neutral")

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"


def load_reviews(path=DATA):
    """Load every review from the CSV file."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Models are trained once and reused.
_theme_model = None
_sentiment_model = None


def _build_model():
    """Create a model using word and character TF-IDF features."""

    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                sublinear_tf=True,
                strip_accents="unicode",
            ),
        ),
        (
            "character",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                sublinear_tf=True,
            ),
        ),
    ])

    return Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])


def _train_models():
    """Train theme and sentiment models from labelled reviews."""

    global _theme_model, _sentiment_model

    if _theme_model is not None:
        return

    rows = load_reviews()

    labelled = [
        row for row in rows
        if row.get("text", "").strip()
        and row.get("theme", "").strip() in THEMES
        and row.get("sentiment", "").strip() in SENTIMENTS
    ]

    if not labelled:
        raise ValueError("No valid labelled reviews found in data/reviews.csv")

    texts = [row["text"] for row in labelled]
    themes = [row["theme"] for row in labelled]
    sentiments = [row["sentiment"] for row in labelled]

    _theme_model = _build_model()
    _sentiment_model = _build_model()

    _theme_model.fit(texts, themes)
    _sentiment_model.fit(texts, sentiments)


def classify(texts: list[str]) -> list[dict]:
    """Predict theme and sentiment for each review."""

    if not texts:
        return []

    _train_models()

    clean_texts = [
        "" if text is None else str(text)
        for text in texts
    ]

    theme_predictions = _theme_model.predict(clean_texts)
    sentiment_predictions = _sentiment_model.predict(clean_texts)

    return [
        {
            "theme": theme,
            "sentiment": sentiment,
        }
        for theme, sentiment in zip(
            theme_predictions,
            sentiment_predictions,
        )
    ]


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """Return the top three negative complaint themes for a seven-day week."""

    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    selected = []

    for index, review in enumerate(reviews):

        try:
            review_date = date.fromisoformat(review["date"])
        except (ValueError, KeyError, TypeError):
            continue

        if not start <= review_date <= end:
            continue

        theme = review.get("theme", "")
        sentiment = review.get("sentiment", "")

        # Use existing labels when both are available.
        if theme and sentiment:
            prediction = {
                "theme": theme,
                "sentiment": sentiment,
            }
        else:
            prediction = classify([review.get("text", "")])[0]

        if (
            prediction["sentiment"] == "negative"
            and prediction["theme"] in THEMES
            and prediction["theme"] != "other"
        ):
            selected.append({
                "theme": prediction["theme"],
                "text": review.get("text", ""),
                "date": review["date"],
                "index": index,
            })

    counts = {}

    for item in selected:
        theme = item["theme"]

        if theme not in counts:
            counts[theme] = []

        counts[theme].append(item)

    sorted_themes = sorted(
        counts,
        key=lambda theme: (-len(counts[theme]), theme),
    )

    report = []

    for theme in sorted_themes[:3]:

        earliest = min(
            counts[theme],
            key=lambda item: (item["date"], item["index"]),
        )

        report.append({
            "theme": theme,
            "count": len(counts[theme]),
            "example": earliest["text"],
        })

    return report
