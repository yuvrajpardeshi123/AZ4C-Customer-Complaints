import pandas as pd

df = pd.read_csv("data/reviews.csv")

print("Dataset shape:")
print(df.shape)

print("\nFirst 10 reviews:")
print(df.head(10))

print("\nColumn information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nTheme distribution:")
print(df["theme"].value_counts())

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())