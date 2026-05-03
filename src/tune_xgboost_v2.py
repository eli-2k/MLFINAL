import os
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from features import add_features
from metric import map_at_3


# tune xgboost around the best model
# use same validation split

TRAIN_PATH = "sources/train.csv"
RESULTS_PATH = "outputs/models/xgboost_tuning_results_v2.csv"

TARGET_COL = "Fertilizer Name"
DROP_COLS = ["id", TARGET_COL]

# load data
train = pd.read_csv(TRAIN_PATH)

# add features
train = add_features(train)

# split features and target
X = train.drop(columns=DROP_COLS)
y = train[TARGET_COL]

# one hot encode categorical columns
X = pd.get_dummies(X)

# encode target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# make train and validation sets
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# fertilizer names
class_names = label_encoder.classes_

# validation labels as names
y_valid_names = label_encoder.inverse_transform(y_valid)

# settings to test
configs = [
    {
        "name": "depth6_current",
        "n_estimators": 700,
        "learning_rate": 0.04,
        "max_depth": 6,
        "min_child_weight": 1,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0
    },
    {
        "name": "depth6_more_trees",
        "n_estimators": 900,
        "learning_rate": 0.035,
        "max_depth": 6,
        "min_child_weight": 1,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0
    },
    {
        "name": "depth6_slow",
        "n_estimators": 1100,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 1,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0
    },
    {
        "name": "depth7",
        "n_estimators": 700,
        "learning_rate": 0.035,
        "max_depth": 7,
        "min_child_weight": 1,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0
    },
    {
        "name": "depth7_regularized",
        "n_estimators": 800,
        "learning_rate": 0.035,
        "max_depth": 7,
        "min_child_weight": 2,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.3,
        "reg_lambda": 2.0
    },
    {
        "name": "depth6_less_reg",
        "n_estimators": 800,
        "learning_rate": 0.035,
        "max_depth": 6,
        "min_child_weight": 1,
        "subsample": 0.95,
        "colsample_bytree": 0.95,
        "reg_alpha": 0.0,
        "reg_lambda": 0.5
    }
]

results = []

best_score = 0
best_name = None

# test each setting
for config in configs:

    print()
    print("training:", config["name"])

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(class_names),
        n_estimators=config["n_estimators"],
        learning_rate=config["learning_rate"],
        max_depth=config["max_depth"],
        min_child_weight=config["min_child_weight"],
        subsample=config["subsample"],
        colsample_bytree=config["colsample_bytree"],
        reg_alpha=config["reg_alpha"],
        reg_lambda=config["reg_lambda"],
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    )

    # train model
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        verbose=100
    )

    # predict probabilities
    valid_probs = model.predict_proba(X_valid)

    # get top 3 predictions
    top3_indexes = np.argsort(valid_probs, axis=1)[:, -3:][:, ::-1]
    top3_predictions = class_names[top3_indexes]

    # calculate score
    score = map_at_3(y_valid_names, top3_predictions)

    print("map@3:", score)

    results.append({
        "name": config["name"],
        "map_at_3": score,
        **config
    })

    if score > best_score:
        best_score = score
        best_name = config["name"]

# save results
os.makedirs("outputs/models", exist_ok=True)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("map_at_3", ascending=False)
results_df.to_csv(RESULTS_PATH, index=False)

print()
print("best xgboost setting:", best_name)
print("best map@3:", best_score)

print()
print(results_df)
print()
print("saved results to:", RESULTS_PATH)