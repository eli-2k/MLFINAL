import os
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning

from features import add_features
from metric import map_at_3


# test whether mlp helps the ensemble
# mlp means multilayer perceptron

warnings.filterwarnings("ignore", category=ConvergenceWarning)

TRAIN_PATH = "sources/train.csv"
RESULTS_PATH = "outputs/models/mlp_ensemble_tuning_results.csv"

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

# shared split for all models
idx = np.arange(len(X))

train_idx, valid_idx = train_test_split(
    idx,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# class names
class_names = label_encoder.classes_
num_classes = len(class_names)

# target split
y_train = y_encoded[train_idx]
y_valid = y_encoded[valid_idx]
y_valid_names = label_encoder.inverse_transform(y_valid)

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

# prepare mlp data
numeric_features = [col for col in X.columns if col not in cat_features]

mlp_preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features)
    ],
    sparse_threshold=0
)

X_mlp_train = mlp_preprocessor.fit_transform(X.iloc[train_idx]).astype(np.float32)
X_mlp_valid = mlp_preprocessor.transform(X.iloc[valid_idx]).astype(np.float32)

# train lightgbm
print()
print("training lightgbm")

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

# train xgboost
print()
print("training xgboost")

xgb_model = XGBClassifier(
    objective="multi:softprob",
    num_class=num_classes,
    n_estimators=800,
    learning_rate=0.035,
    max_depth=7,
    min_child_weight=2,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.3,
    reg_lambda=2.0,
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

# train mlp
print()
print("training mlp")

mlp_model = MLPClassifier(
    hidden_layer_sizes=(256, 256, 128, 64),
    activation="relu",
    solver="adam",
    alpha=0.0005,
    batch_size=8192,
    learning_rate_init=0.001,
    max_iter=30,
    early_stopping=True,
    validation_fraction=0.10,
    n_iter_no_change=5,
    random_state=42,
    verbose=True
)

mlp_model.fit(X_mlp_train, y_train)

# get probabilities
lgb_probs = lgb_model.predict_proba(X_lgb_valid)
xgb_probs = xgb_model.predict_proba(X_xgb_valid)
mlp_probs = mlp_model.predict_proba(X_mlp_valid)

# align mlp columns just in case
aligned_mlp_probs = np.zeros((len(X_mlp_valid), num_classes))

for i, class_id in enumerate(mlp_model.classes_):
    aligned_mlp_probs[:, class_id] = mlp_probs[:, i]

mlp_probs = aligned_mlp_probs

# score probability matrix
def score_probs(probs):
    top3_indexes = np.argsort(probs, axis=1)[:, -3:][:, ::-1]
    top3_predictions = class_names[top3_indexes]
    return map_at_3(y_valid_names, top3_predictions)

# individual model scores
print()
print("lightgbm map@3:", score_probs(lgb_probs))
print("xgboost map@3:", score_probs(xgb_probs))
print("mlp map@3:", score_probs(mlp_probs))

# tune blend weights
results = []

best_score = 0
best_lgb_weight = None
best_xgb_weight = None
best_mlp_weight = None

for lgb_i in range(0, 101, 5):
    for xgb_i in range(0, 101 - lgb_i, 5):

        mlp_i = 100 - lgb_i - xgb_i

        lgb_weight = lgb_i / 100
        xgb_weight = xgb_i / 100
        mlp_weight = mlp_i / 100

        blend_probs = (
            lgb_weight * lgb_probs
            + xgb_weight * xgb_probs
            + mlp_weight * mlp_probs
        )

        score = score_probs(blend_probs)

        results.append({
            "lgb_weight": lgb_weight,
            "xgb_weight": xgb_weight,
            "mlp_weight": mlp_weight,
            "map_at_3": score
        })

        if score > best_score:
            best_score = score
            best_lgb_weight = lgb_weight
            best_xgb_weight = xgb_weight
            best_mlp_weight = mlp_weight

# save results
os.makedirs("outputs/models", exist_ok=True)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("map_at_3", ascending=False)
results_df.to_csv(RESULTS_PATH, index=False)

print()
print("best ensemble map@3:", best_score)
print("best lightgbm weight:", best_lgb_weight)
print("best xgboost weight:", best_xgb_weight)
print("best mlp weight:", best_mlp_weight)

print()
print("top 10 blends:")
print(results_df.head(10))

print()
print("saved results to:", RESULTS_PATH)