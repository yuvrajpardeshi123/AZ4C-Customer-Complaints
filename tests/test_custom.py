
from reviews.classifier import classify, weekly_report


def test_empty_input():
    assert classify([]) == []


def test_classification_output_structure():
    results = classify([
        "The food was very cold",
        "The delivery was late"
    ])

    assert len(results) == 2

    for result in results:
        assert set(result.keys()) == {"theme", "sentiment"}
        assert result["theme"] in {
            "late_delivery", "cold_food", "wrong_item",
            "rude_staff", "price", "app_issue", "other"
        }
        assert result["sentiment"] in {
            "positive", "negative", "neutral"
        }


def test_hinglish_reviews():
    results = classify([
        "Khana bilkul thanda tha",
        "Delivery bahut late hui"
    ])

    assert len(results) == 2
    assert results[0]["theme"] == "cold_food"
    assert results[1]["theme"] == "late_delivery"


def test_weekly_report_excludes_other():
    reviews = [
        {
            "date": "2026-12-01",
            "text": "Delivery was late",
            "theme": "late_delivery",
            "sentiment": "negative"
        },
        {
            "date": "2026-12-02",
            "text": "Amazing food",
            "theme": "other",
            "sentiment": "negative"
        }
    ]

    report = weekly_report(reviews, "2026-12-01")

    assert all(item["theme"] != "other" for item in report)


def test_weekly_report_empty_data():
    assert weekly_report([], "2026-12-01") == []

def test_multiple_complaints():
    results = classify([
        "Food was cold and delivery was late"
    ])

    assert len(results) == 1
    assert results[0]["theme"] in {
        "cold_food", "late_delivery"
    }


def test_sarcastic_review():
    results = classify([
        "Amazing service, waited three hours for my order"
    ])

    assert results[0]["sentiment"] == "negative"


def test_invalid_week_date():
    import pytest

    with pytest.raises(ValueError):
        weekly_report([], "invalid-date")