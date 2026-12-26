import pandas as pd

df = pd.read_csv("data/dataset.csv")

print("Dataset shape:")
print(df.shape)

print("\nFirst five examples:")
print(df.head())

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nClass percentage:")
print(df["label"].value_counts(normalize=True) * 100)