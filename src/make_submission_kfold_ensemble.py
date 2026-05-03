import os
import numpy as np
import pandas as pd
import lightgbm as lgb

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from features import add_features
from metric import map_at_3


# make k fold ensemble submission
# use lightgbm and xgboost

TRAIN_PATH = "sources/train.csv"
TEST_PATH = "sources/test.csv"
SUBMISSION_PATH = "outputs/submissions/submission_kfold_lgb_xgb_ensemble.csv"

TARGET_COL = "Fertilizer Name"
DROP_COLS = ["id", TARGET_COL]

N_FOLDS = 3
LGB_WEIGHT = 0.35
XGB_WEIGHT = 0.65

# load data
train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

# save test ids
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

# get class names
class_names = label_encoder.classes_
num_classes = len(class_names)

# categorical columns
cat_features = ["Soil Type", "Crop Type", "Soil_Crop"]

# prepare lightgbm data
X_lgb = X.copy()
X_test_lgb = X_test.copy()

# make category values consistent in train and test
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

# arrays to store predictions
oof_lgb_probs = np.zeros((len(X), num_classes))
oof_xgb_probs = np.zeros((len(X), num_classes))

test_lgb_probs = np.zeros((len(X_test), num_classes))
test_xgb_probs = np.zeros((len(X_test), num_classes))

# create folds
skf = StratifiedKFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=42
)

# train one model per fold
for fold, (train_idx, valid_idx) in enumerate(skf.split(X, y_encoded), start=1):

    print()
    print("fold", fold, "of", N_FOLDS)

    # split lightgbm data
    X_lgb_train = X_lgb.iloc[train_idx]
    X_lgb_valid = X_lgb.iloc[valid_idx]

    # split xgboost data
    X_xgb_train = X_xgb.iloc[train_idx]
    X_xgb_valid = X_xgb.iloc[valid_idx]

    # split target
    y_train = y_encoded[train_idx]
    y_valid = y_encoded[valid_idx]

    # create lightgbm model
    lgb_model = LGBMClassifier(
        objective="multiclass",
        num_class=num_classes,
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        subsample=0.90,
        colsample_bytree=0.90,
        reg_alpha=0.1,
        reg_lambda=0.1,
        force_col_wise=True,
        random_state=42 + fold,
        n_jobs=-1
    )

    # train lightgbm
    lgb_model.fit(
        X_lgb_train,
        y_train,
        eval_set=[(X_lgb_valid, y_valid)],
        eval_metric="multi_logloss",
        categorical_feature=cat_features,
        callbacks=[
            lgb.early_stopping(100),
            lgb.log_evaluation(100)
        ]
    )

    # save lightgbm validation and test probabilities
    oof_lgb_probs[valid_idx] = lgb_model.predict_proba(X_lgb_valid)
    test_lgb_probs += lgb_model.predict_proba(X_test_lgb) / N_FOLDS

    # create xgboost model
    xgb_model = XGBClassifier(
        objective="multi:softprob",
        num_class=num_classes,
        n_estimators=700,
        learning_rate=0.04,
        max_depth=5,
        subsample=0.90,
        colsample_bytree=0.90,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=42 + fold,
        n_jobs=-1
    )

    # train xgboost
    xgb_model.fit(
        X_xgb_train,
        y_train,
        eval_set=[(X_xgb_valid, y_valid)],
        verbose=100
    )

    # save xgboost validation and test probabilities
    oof_xgb_probs[valid_idx] = xgb_model.predict_proba(X_xgb_valid)
    test_xgb_probs += xgb_model.predict_proba(X_test_xgb) / N_FOLDS

    # score this fold
    fold_lgb_probs = oof_lgb_probs[valid_idx]
    fold_xgb_probs = oof_xgb_probs[valid_idx]

    fold_ensemble_probs = (LGB_WEIGHT * fold_lgb_probs) + (XGB_WEIGHT * fold_xgb_probs)

    fold_top3_idx = np.argsort(fold_ensemble_probs, axis=1)[:, -3:][:, ::-1]
    fold_top3_preds = class_names[fold_top3_idx]

    y_valid_names = label_encoder.inverse_transform(y_valid)
    fold_score = map_at_3(y_valid_names, fold_top3_preds)

    print("fold map@3:", fold_score)

# score full out of fold predictions
oof_ensemble_probs = (LGB_WEIGHT * oof_lgb_probs) + (XGB_WEIGHT * oof_xgb_probs)

oof_top3_idx = np.argsort(oof_ensemble_probs, axis=1)[:, -3:][:, ::-1]
oof_top3_preds = class_names[oof_top3_idx]

oof_score = map_at_3(y.values, oof_top3_preds)

print()
print("full oof map@3:", oof_score)

# blend test probabilities
test_ensemble_probs = (LGB_WEIGHT * test_lgb_probs) + (XGB_WEIGHT * test_xgb_probs)

# get top 3 test predictions
test_top3_idx = np.argsort(test_ensemble_probs, axis=1)[:, -3:][:, ::-1]
test_top3_preds = class_names[test_top3_idx]

# convert top 3 predictions into strings
prediction_strings = [" ".join(row) for row in test_top3_preds]

# create submission
submission = pd.DataFrame({
    "id": test_ids,
    "Fertilizer Name": prediction_strings
})

# save submission
os.makedirs("outputs/submissions", exist_ok=True)
submission.to_csv(SUBMISSION_PATH, index=False)

print()
print("saved submission to:", SUBMISSION_PATH)
print()
print(submission.head())