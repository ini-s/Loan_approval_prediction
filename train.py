import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import dump
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, plot_tree

sns.set(style="whitegrid")


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def preprocess(df: pd.DataFrame):
    # drop id column if present
    if "loan_id" in df.columns:
        df = df.drop(columns=["loan_id"])

    # repair residential_assets_value negatives (if present)
    if "residential_assets_value" in df.columns:
        df["residential_assets_value"] = df["residential_assets_value"].apply(
            lambda x: max(x, 0) if pd.notnull(x) else x)

    if "loan_status" not in df.columns:
        raise KeyError("Expected column 'loan_status' in dataset")

    X = df.drop(columns=["loan_status"])
    y = df["loan_status"]

    # one-hot a few known categorical columns if present
    cat_cols = [c for c in ["no_of_dependents",
                            "education", "self_employed"] if c in X.columns]
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    return X, y


def plot_and_save_confusion(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred)
    labels = np.unique(y_true)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def train_decision_tree(X_train, y_train, cv=5):
    pipeline = Pipeline([("dtc", DecisionTreeClassifier(random_state=42))])
    param_grid = {
        "dtc__max_depth": [2, 3, 5, 7],
        "dtc__min_samples_leaf": [1, 2, 4],
        "dtc__min_samples_split": [2, 5, 10],
        "dtc__criterion": ["gini", "entropy"],
    }
    gs = GridSearchCV(pipeline, param_grid=param_grid,
                      cv=cv, scoring="roc_auc", n_jobs=-1)
    gs.fit(X_train, y_train)
    return gs


def train_xgboost(X_train, y_train):
    # map labels to binary if necessary
    if y_train.dtype == "object":
        y_enc = y_train.map({"Approved": 1, "Rejected": 0})
    else:
        y_enc = y_train
    xgb = XGBClassifier(
        random_state=42, use_label_encoder=False, eval_metric="logloss")
    xgb.fit(X_train, y_enc)
    return xgb


def main(args):
    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    Path(Path(args.output_model).parent).mkdir(parents=True, exist_ok=True)

    print("Loading data:", args.data)
    df = load_data(args.data)

    print("Preprocessing...")
    X, y = preprocess(df)
    print("X shape:", X.shape, "y shape:", y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y,
        random_state=args.random_state)
    print("Split shapes ->", X_train.shape, X_test.shape)

    print("Training Decision Tree with GridSearchCV...")
    dtc_gs = train_decision_tree(X_train, y_train, cv=args.cv)
    best = dtc_gs.best_estimator_
    print("Best params:", dtc_gs.best_params_)

    y_pred = best.predict(X_test)
    print("Accuracy (DT):", accuracy_score(y_test, y_pred))
    try:
        y_prob = best.predict_proba(X_test)[:, 1]
        if y_test.dtype == "object":
            y_test_enc = y_test.map({"Approved": 1, "Rejected": 0})
        else:
            y_test_enc = y_test
        print("ROC AUC (DT):", roc_auc_score(y_test_enc, y_prob))
    except Exception:
        pass

    print("Classification report (DT):")
    print(classification_report(y_test, y_pred))

    # save model
    dump(best, args.output_model)
    print("Saved DT model to:", args.output_model)

    # save confusion matrix
    cm_path = os.path.join(args.results_dir, "confusion_matrix_dt.png")
    plot_and_save_confusion(y_test, y_pred, cm_path)
    print("Saved confusion matrix to:", cm_path)

    # optional XGBoost
    if args.train_xgb:
        print("Training XGBoost...")
        xgb_model = train_xgboost(X_train, y_train)
        # evaluate
        if y_test.dtype == "object":
            y_test_enc = y_test.map({"Approved": 1, "Rejected": 0})
        else:
            y_test_enc = y_test
        xgb_pred = xgb_model.predict(X_test)
        xgb_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
        print("XGB Accuracy:", accuracy_score(y_test_enc, xgb_pred))
        print("XGB ROC AUC:", roc_auc_score(y_test_enc, xgb_pred_proba))
        dump(xgb_model, args.output_model.replace(".joblib", "_xgb.joblib"))
        print("Saved XGB model:", args.output_model.replace(
            ".joblib", "_xgb.joblib"))

        # try saving a plotted tree (may be large)
        try:
            fig, ax = plt.subplots(figsize=(12, 12))
            plot_tree(xgb_model, ax=ax, num_trees=0)
            tree_path = os.path.join(args.results_dir, "xgb_tree.png")
            plt.savefig(tree_path)
            plt.close()
            print("Saved XGBoost tree to:", tree_path)
        except Exception as e:
            print("Could not plot tree:", e)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train loan approval models")
    parser.add_argument("--data", type=str, required=True,
                        help="Path to CSV file")
    parser.add_argument("--output-model", type=str,
                        default="models/loan_model.joblib",
                        help="Path to save modal")
    parser.add_argument("--results-dir", type=str,
                        default="results", help="Where to save plots")
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--train-xgb", action="store_true",
                        help="Also train XGBoost")
    args = parser.parse_args()
    main(args)
