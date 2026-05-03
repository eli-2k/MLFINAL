import os
import numpy as np
import pandas as pd
import lightgbm as lgb

from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from features import add_features
from metric import map_at_3


# train first lightgbm model
# score it locally with map@3

TRAIN_PATH = "sources/train.csv"
MODEL_PATH = "outputs/models/lightgbm_baseline.txt"

TARGET_COL = "Fertilizer Name"
DROP_COLS = ["id", TARGET_COL]

# load data
train = pd.read_csv(TRAIN_PATH)

# add extra features
train = add_features(train)

# split features and target
X = train.drop(columns=DROP_COLS)
y = train[TARGET_COL]

# encode target labels as numbers
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# categorical columns
cat_features = ["Soil Type", "Crop Type", "Soil_Crop"]

# convert categorical columns to category type
for col in cat_features:
    X[col] = X[col].astype("category")

# make train and validation sets
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# create model
model = LGBMClassifier(
    objective="multiclass",
    num_class=len(label_encoder.classes_),
    n_estimators=1500,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=-1,
    subsample=0.90,
    colsample_bytree=0.90,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    n_jobs=-1
)

# train model
model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    eval_metric="multi_logloss",
    categorical_feature=cat_features,
    callbacks=[
        lgb.early_stopping(100),
        lgb.log_evaluation(100)
    ]
)

# get class probabilities
valid_probs = model.predict_proba(X_valid)

# get fertilizer names
class_names = label_encoder.classes_

# get top 3 predictions
top3_indexes = np.argsort(valid_probs, axis=1)[:, -3:][:, ::-1]
top3_predictions = class_names[top3_indexes]

# convert validation labels back to fertilizer names
y_valid_names = label_encoder.inverse_transform(y_valid)

# calculate map@3
score = map_at_3(y_valid_names, top3_predictions)

print()
print("validation map@3:", score)

# save model
os.makedirs("outputs/models", exist_ok=True)
model.booster_.save_model(MODEL_PATH)

print("saved model to:", MODEL_PATH)

# show example predictions
print()
print("example top 3 validation predictions:")
for i in range(5):
    print("actual:", y_valid_names[i], "| predicted:", top3_predictions[i])