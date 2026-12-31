
import pandas as pd
from time import perf_counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report


# 1. Load the labelled dataset
df = pd.read_csv("data/reviews.csv")

# Keep only reviews having both labels
df = df.dropna(subset=["text", "theme", "sentiment"])
df = df[
    (df["theme"].astype(str).str.strip() != "") &
    (df["sentiment"].astype(str).str.strip() != "")
].copy()

X = df["text"].astype(str)
y_theme = df["theme"]
y_sentiment = df["sentiment"]

print("Total labelled reviews:", len(df))


# 2. Split data into training and testing
X_train, X_test, yt_train, yt_test, ys_train, ys_test = (
    train_test_split(
        X,
        y_theme,
        y_sentiment,
        test_size=0.20,
        random_state=42,
        stratify=y_theme
    )
)

print("Training reviews:", len(X_train))
print("Testing reviews:", len(X_test))


# 3. Keyword-based baseline
def keyword_theme(text):
    text = text.lower()

    keywords = {
        "late_delivery": ["late", "delay", "waiting", "delayed"],
        "cold_food": ["cold", "thanda", "freezing"],
        "wrong_item": ["missing", "wrong order", "galat"],
        "rude_staff": ["rude", "shouted", "bad language"],
        "price": ["expensive", "costly", "mehenga", "overpriced"],
        "app_issue": ["app", "payment", "coupon", "otp", "crashed"]
    }

    for theme, words in keywords.items():
        if any(word in text for word in words):
            return theme

    return "other"


def keyword_sentiment(text):
    text = text.lower()

    negative = [
        "bad", "cold", "late", "rude", "missing",
        "wrong", "expensive", "crashed", "worst",
        "not working", "delay", "terrible"
    ]

    positive = [
        "good", "great", "amazing", "loved",
        "tasty", "excellent", "happy", "yummy"
    ]

    if any(word in text for word in negative):
        return "negative"

    if any(word in text for word in positive):
        return "positive"

    return "neutral"



# Measure keyword prediction time
keyword_start = perf_counter()

keyword_theme_predictions = [
    keyword_theme(text) for text in X_test
]

keyword_sentiment_predictions = [
    keyword_sentiment(text) for text in X_test
]

keyword_time = perf_counter() - keyword_start


keyword_sentiment_predictions = [
    keyword_sentiment(text) for text in X_test
]

keyword_time = perf_counter() - keyword_start

keyword_sentiment_predictions = [
    keyword_sentiment(text) for text in X_test
]


# 4. Machine Learning model for theme
from sklearn.pipeline import FeatureUnion

theme_model = Pipeline([
    ("features", FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            sublinear_tf=True
        ))
    ])),
    ("classifier", LogisticRegression(
        max_iter=1500,
        class_weight="balanced",
        random_state=42
    ))
])

# Measure ML training time
training_start = perf_counter()

theme_model.fit(X_train, yt_train)

ml_start = perf_counter()


ml_sentiment_predictions = sentiment_model.predict(X_test) if False else None


# 5. Machine Learning model for sentiment
sentiment_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

sentiment_model.fit(X_train, ys_train)

training_time = perf_counter() - training_start

# Measure ML prediction time
prediction_start = perf_counter()

ml_theme_predictions = theme_model.predict(X_test)
ml_sentiment_predictions = sentiment_model.predict(X_test)

prediction_time = perf_counter() - prediction_start


# 6. Calculate accuracy
print("\n========== RESULTS ==========")

print("\nKEYWORD APPROACH")
print(
    "Theme accuracy:",
    round(accuracy_score(yt_test, keyword_theme_predictions), 4)
)
print(
    "Sentiment accuracy:",
    round(accuracy_score(ys_test, keyword_sentiment_predictions), 4)
)

print("\nMACHINE LEARNING APPROACH")
print(
    "Theme accuracy:",
    round(accuracy_score(yt_test, ml_theme_predictions), 4)
)
print(
    "Sentiment accuracy:",
    round(accuracy_score(ys_test, ml_sentiment_predictions), 4)
)

print("\nExperiment completed!")

# 7. Detailed evaluation

print("\n========== THEME CLASSIFICATION DETAILS ==========")

print(classification_report(
    yt_test,
    ml_theme_predictions,
    zero_division=0
))

print("\n========== SENTIMENT CLASSIFICATION DETAILS ==========")

print(classification_report(
    ys_test,
    ml_sentiment_predictions,
    zero_division=0
))

# 8. Processing time per 1,000 reviews

test_count = len(X_test)

print("\n========== PROCESSING TIME ==========")

print(
    "Keyword time per 1000 reviews:",
    round((keyword_time / test_count) * 1000, 4),
    "seconds"
)

print(
    "ML training time:",
    round(training_time, 4),
    "seconds"
)

print(
    "ML prediction time per 1000 reviews:",
    round((prediction_time / test_count) * 1000, 4),
    "seconds"
)

print(
    "Estimated money cost:",
    "₹0 additional software/API cost using local free tools"
)