import os
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split

from features import add_features
from metric import map_at_3


# train first catboost model
# score it locally with map@3

# helpful constants
TRAIN_PATH = "sources/train.csv"
MODEL_PATH = "outputs/models/catboost_baseline.cbm"

TARGET_COL = "Fertilizer Name"
DROP_COLS = ["id", TARGET_COL]

# load data
train = pd.read_csv(TRAIN_PATH)

# add extra features
train = add_features(train)

# split features and target
X = train.drop(columns=DROP_COLS)
y = train[TARGET_COL]

# categorical columns for catboost
cat_features = ["Soil Type", "Crop Type", "Soil_Crop"]

# make train and validation sets
X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# create model
model = CatBoostClassifier(loss_function="MultiClass", eval_metric="MultiClass", iterations=500, learning_rate=0.08, depth=6, random_seed=42, allow_writing_files=False, verbose=100)

# train model
model.fit(X_train, y_train, cat_features=cat_features, eval_set=(X_valid, y_valid), early_stopping_rounds=50)

# get class probabilities
valid_probs = model.predict_proba(X_valid)

# get fertilizer names
class_names = np.array(model.classes_)

# get top 3 predictions
top3_indexes = np.argsort(valid_probs, axis=1)[:, -3:][:, ::-1]
top3_predictions = class_names[top3_indexes]

# calculate map@3
score = map_at_3(y_valid.values, top3_predictions)

print()
print("validation map@3:", score)

# save model
os.makedirs("outputs/models", exist_ok=True)
model.save_model(MODEL_PATH)

print("saved model to:", MODEL_PATH)

# show example predictions
print()
print("example top 3 validation predictions:")
for i in range(5):
    print("actual:", y_valid.values[i], "| predicted:", top3_predictions[i])