import os
import numpy as np
import pandas as pd
import lightgbm as lgb

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

from features import add_features


# make tuned ensemble v2 submission
# use tuned lightgbm and tuned xgboost

TRAIN_PATH = "sources/train.csv"
TEST_PATH = "sources/test.csv"
SUBMISSION_PATH = "outputs/submissions/submission_tuned_lgb_xgb_ensemble_v2.csv"

TARGET_COL = "Fertilizer Name"
DROP_COLS = ["id", TARGET_COL]

LGB_WEIGHT = 0.25
XGB_WEIGHT = 0.75

# load data
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

# save test ids
test_ids = test["id"]

# add features
train = add_features(train)
test = add_features(test)

# split features and target
X = train.drop(columns=DROP_COLS)
y = train[TARGET_COL]

X_test = test.drop(columns=["id"])

# encode target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# get fertilizer names
class_names = label_encoder.classes_
num_classes = len(class_names)

# categorical columns
cat_features = ["Soil Type", "Crop Type", "Soil_Crop"]

# prepare lightgbm data
X_lgb = X.copy()
X_test_lgb = X_test.copy()

# make category values consistent
for col in cat_features:
    all_categories = sorted(
        set(X_lgb[col].astype(str).unique()) |
        set(X_test_lgb[col].astype(str).unique())
    )

    X_lgb[col] = pd.Categorical(X_lgb[col].astype(str), categories=all_categories)
    X_test_lgb[col] = pd.Categorical(X_test_lgb[col].astype(str), categories=all_categories)

# prepare xgboost data
X_xgb = pd.get_dummies(X)
X_test_xgb = pd.get_dummies(X_test)

# make train and test columns match
X_test_xgb = X_test_xgb.reindex(columns=X_xgb.columns, fill_value=0)

# create tuned lightgbm
lgb_model = LGBMClassifier(
    objective="multiclass",
    num_class=num_classes,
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

# train lightgbm on all data
lgb_model.fit(
    X_lgb,
    y_encoded,
    categorical_feature=cat_features,
    callbacks=[
        lgb.log_evaluation(100)
    ]
)

# create tuned xgboost
xgb_model = XGBClassifier(
    objective="multi:softprob",
    num_class=num_classes,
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

# train xgboost on all data
xgb_model.fit(X_xgb, y_encoded, verbose=100)

# predict probabilities
lgb_probs = lgb_model.predict_proba(X_test_lgb)
xgb_probs = xgb_model.predict_proba(X_test_xgb)

# blend probabilities
ensemble_probs = (LGB_WEIGHT * lgb_probs) + (XGB_WEIGHT * xgb_probs)

# get top 3 predictions
top3_indexes = np.argsort(ensemble_probs, axis=1)[:, -3:][:, ::-1]
top3_predictions = class_names[top3_indexes]

# turn top 3 into kaggle format
prediction_strings = [" ".join(row) for row in top3_predictions]

# create submission
submission = pd.DataFrame({
    "id": test_ids,
    "Fertilizer Name": prediction_strings
})

# save submission
os.makedirs("outputs/submissions", exist_ok=True)
submission.to_csv(SUBMISSION_PATH, index=False)

print("saved submission to:", SUBMISSION_PATH)
print()
print(submission.head())