import pandas as pd

# file checks that the Kaggle data loads correctly

# train.csv: features and the correct fertilizer labels
# test.csv: features only
# sample_submission.csv: format for Kaggle submission
train = pd.read_csv("sources/train.csv")
test = pd.read_csv("sources/test.csv")
sample_submission = pd.read_csv("sources/sample_submission.csv")

# size of each dataset.
# shape (number of rows, number of columns).
print("Train shape:", train.shape)
print("Test shape:", test.shape)
print("Sample submission shape:", sample_submission.shape)

# column names
print("\nTrain columns:")
print(train.columns.tolist())

print("\nTest columns:")
print(test.columns.tolist())

# first few rows
print("\nFirst 5 rows of train:")
print(train.head())

# number of examples for each fertilizer
print("\nTarget class counts:")
print(train["Fertilizer Name"].value_counts())

# check for missing values.
print("\nMissing values in train:")
print(train.isna().sum())

print("\nMissing values in test:")
print(test.isna().sum())

# first few rows of sample submission.
print("\nSample submission:")
print(sample_submission.head())