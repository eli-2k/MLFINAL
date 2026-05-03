import os
import numpy as np
import pandas as pd
import lightgbm as lgb

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

from features import add_features


# make first ensemble submission
# use lightgbm and xgboost

TRAIN_PATH = "sources/train.csv"
TEST_PATH = "sources/test.csv"
SUBMISSION_PATH = "outputs/submissions/submission_lgb_xgb_ensemble.csv"

TARGET_COL = "Fertilizer Name"
DROP_COLS = ["id", TARGET_COL]

LGB_WEIGHT = 0.35
XGB_WEIGHT = 0.65

# load data
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

# save test ids for submission
test_ids = test["id"]

# add extra features
train = add_features(train)
test = add_features(test)

# split features and target
X = train.drop(columns=DROP_COLS)
y = train[TARGET_COL]

X_test = test.drop(columns=["id"])

# encode target labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# categorical columns
cat_features = ["Soil Type", "Crop Type", "Soil_Crop"]

# prepare lightgbm data
X_lgb = X.copy()
X_test_lgb = X_test.copy()

for col in cat_features:
    X_lgb[col] = X_lgb[col].astype("category")
    X_test_lgb[col] = X_test_lgb[col].astype("category")

# prepare xgboost data
X_xgb = pd.get_dummies(X)
X_test_xgb = pd.get_dummies(X_test)

# make sure train and test have same xgboost columns
X_test_xgb = X_test_xgb.reindex(columns=X_xgb.columns, fill_value=0)

# create lightgbm model
lgb_model = LGBMClassifier(
    objective="multiclass",
    num_class=len(label_encoder.classes_),
    n_estimators=1170,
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

# train lightgbm on all data
lgb_model.fit(
    X_lgb,
    y_encoded,
    categorical_feature=cat_features,
    callbacks=[
        lgb.log_evaluation(100)
    ]
)

# create xgboost model
xgb_model = XGBClassifier(
    objective="multi:softprob",
    num_class=len(label_encoder.classes_),
    n_estimators=700,
    learning_rate=0.04,
    max_depth=5,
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

# get fertilizer names
class_names = label_encoder.classes_

# get top 3 predictions
top3_indexes = np.argsort(ensemble_probs, axis=1)[:, -3:][:, ::-1]
top3_predictions = class_names[top3_indexes]

# combine top 3 into one string
prediction_strings = [" ".join(row) for row in top3_predictions]

# create submission file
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