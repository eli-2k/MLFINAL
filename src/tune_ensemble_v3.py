import numpy as np
import pandas as pd
import lightgbm as lgb

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from features import add_features
from metric import map_at_3


# tune ensemble weights
# use tuned lightgbm and tuned xgboost

TRAIN_PATH = "sources/train.csv"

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

# make shared validation split
idx = np.arange(len(X))

train_idx, valid_idx = train_test_split(
    idx,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# categorical columns
cat_features = ["Soil Type", "Crop Type", "Soil_Crop"]

# prepare lightgbm data
X_lgb = X.copy()

for col in cat_features:
    X_lgb[col] = X_lgb[col].astype("category")

X_lgb_train = X_lgb.iloc[train_idx]
X_lgb_valid = X_lgb.iloc[valid_idx]

# prepare xgboost data
X_xgb = pd.get_dummies(X)

X_xgb_train = X_xgb.iloc[train_idx]
X_xgb_valid = X_xgb.iloc[valid_idx]

# target split
y_train = y_encoded[train_idx]
y_valid = y_encoded[valid_idx]

# fertilizer names
class_names = label_encoder.classes_
y_valid_names = label_encoder.inverse_transform(y_valid)

# train tuned lightgbm
lgb_model = LGBMClassifier(
    objective="multiclass",
    num_class=len(class_names),
    n_estimators=916,
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=20,
    subsample=0.90,
    colsample_bytree=0.90,
    reg_alpha=0.1,
    reg_lambda=0.1,
    force_col_wise=True,
    random_state=42,
    n_jobs=-1
)

lgb_model.fit(
    X_lgb_train,
    y_train,
    eval_set=[(X_lgb_valid, y_valid)],
    eval_metric="multi_logloss",
    categorical_feature=cat_features,
    callbacks=[
        lgb.log_evaluation(100)
    ]
)

# train tuned xgboost
xgb_model = XGBClassifier(
    objective="multi:softprob",
    num_class=len(class_names),
    n_estimators=700,
    learning_rate=0.04,
    max_depth=6,
    min_child_weight=1,
    subsample=0.90,
    colsample_bytree=0.90,
    reg_alpha=0.1,
    reg_lambda=1.0,
    tree_method="hist",
    eval_metric="mlogloss",
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(
    X_xgb_train,
    y_train,
    eval_set=[(X_xgb_valid, y_valid)],
    verbose=100
)

# get probabilities
lgb_probs = lgb_model.predict_proba(X_lgb_valid)
xgb_probs = xgb_model.predict_proba(X_xgb_valid)

# score probability matrix
def score_probs(probs):
    top3_indexes = np.argsort(probs, axis=1)[:, -3:][:, ::-1]
    top3_predictions = class_names[top3_indexes]
    return map_at_3(y_valid_names, top3_predictions)

print()
print("tuned lightgbm map@3:", score_probs(lgb_probs))
print("tuned xgboost map@3:", score_probs(xgb_probs))

print()
print("ensemble scores:")

best_score = 0
best_lgb_weight = None

# test weights by 0 01
for lgb_weight in np.arange(0.0, 1.01, 0.01):

    xgb_weight = 1.0 - lgb_weight

    ensemble_probs = (lgb_weight * lgb_probs) + (xgb_weight * xgb_probs)

    score = score_probs(ensemble_probs)

    if score > best_score:
        best_score = score
        best_lgb_weight = lgb_weight

    if round(lgb_weight, 2) % 0.05 == 0:
        print(
            "lgb weight:",
            round(lgb_weight, 2),
            "| xgb weight:",
            round(xgb_weight, 2),
            "| map@3:",
            score
        )

print()
print("best ensemble map@3:", best_score)
print("best lightgbm weight:", round(best_lgb_weight, 2))
print("best xgboost weight:", round(1.0 - best_lgb_weight, 2))