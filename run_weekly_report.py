
from datetime import date, timedelta
from reviews.classifier import load_reviews, weekly_report

def main():
    reviews = load_reviews()

    # Collect valid review dates.
    dates = []

    for review in reviews:
        try:
            dates.append(date.fromisoformat(review["date"]))
        except (ValueError, KeyError, TypeError):
            continue

    if not dates:
        print("No valid review dates found.")
        return

    first_date = min(dates)
    last_date = max(dates)

    print("\nCUSTOMER COMPLAINTS - WEEKLY REPORT")
    print("=" * 50)

    # Display consecutive seven-day reporting periods.
    week_start = first_date
    week_number = 1

    while week_start <= last_date:
        week_end = week_start + timedelta(days=6)

        report = weekly_report(
            reviews,
            week_start.isoformat()
        )

        print(f"\nWEEK {week_number}")
        print(f"Period: {week_start} to {week_end}")
        print("-" * 50)

        if not report:
            print("No negative complaints found.")
        else:
            for item in report:
                print(f"Theme: {item['theme']}")
                print(f"Complaints: {item['count']}")
                print(f"Example: {item['example']}")
                print()

        week_start += timedelta(days=7)
        week_number += 1

if __name__ == "__main__":
    main()