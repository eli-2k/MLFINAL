import os
import numpy as np
import pandas as pd
import lightgbm as lgb

from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from features import add_features
from metric import map_at_3


# tune lightgbm settings
# use the same validation split as before

TRAIN_PATH = "sources/train.csv"
RESULTS_PATH = "outputs/models/lightgbm_tuning_results.csv"

TARGET_COL = "Fertilizer Name"
DROP_COLS = ["id", TARGET_COL]

# load data
train = pd.read_csv(TRAIN_PATH)

# add features
train = add_features(train)

# split features and target
X = train.drop(columns=DROP_COLS)
y = train[TARGET_COL]

# encode target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# categorical columns
cat_features = ["Soil Type", "Crop Type", "Soil_Crop"]

# convert categorical columns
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

# fertilizer names
class_names = label_encoder.classes_

# validation labels as names
y_valid_names = label_encoder.inverse_transform(y_valid)

# settings to test
configs = [
    {
        "name": "baseline",
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1
    },
    {
        "name": "more_leaves",
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_child_samples": 20,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1
    },
    {
        "name": "fewer_leaves",
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_child_samples": 20,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1
    },
    {
        "name": "more_regularized",
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0
    },
    {
        "name": "lower_sampling",
        "n_estimators": 1500,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1
    },
    {
        "name": "slower_learning",
        "n_estimators": 2200,
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1
    }
]

results = []

best_score = 0
best_name = None
best_iteration = None

# test each setting
for config in configs:

    print()
    print("training:", config["name"])

    model = LGBMClassifier(
        objective="multiclass",
        num_class=len(class_names),
        n_estimators=config["n_estimators"],
        learning_rate=config["learning_rate"],
        num_leaves=config["num_leaves"],
        min_child_samples=config["min_child_samples"],
        subsample=config["subsample"],
        colsample_bytree=config["colsample_bytree"],
        reg_alpha=config["reg_alpha"],
        reg_lambda=config["reg_lambda"],
        force_col_wise=True,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="multi_logloss",
        categorical_feature=cat_features,
        callbacks=[
            lgb.early_stopping(100, verbose=False)
        ]
    )

    # predict probabilities
    valid_probs = model.predict_proba(X_valid)

    # get top 3 predictions
    top3_indexes = np.argsort(valid_probs, axis=1)[:, -3:][:, ::-1]
    top3_predictions = class_names[top3_indexes]

    # calculate score
    score = map_at_3(y_valid_names, top3_predictions)

    print("map@3:", score)
    print("best iteration:", model.best_iteration_)

    results.append({
        "name": config["name"],
        "map_at_3": score,
        "best_iteration": model.best_iteration_,
        **config
    })

    if score > best_score:
        best_score = score
        best_name = config["name"]
        best_iteration = model.best_iteration_

# save results
os.makedirs("outputs/models", exist_ok=True)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("map_at_3", ascending=False)
results_df.to_csv(RESULTS_PATH, index=False)

print()
print("best lightgbm setting:", best_name)
print("best map@3:", best_score)
print("best iteration:", best_iteration)

print()
print(results_df)
print()
print("saved results to:", RESULTS_PATH)