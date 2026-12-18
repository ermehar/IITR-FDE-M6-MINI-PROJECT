# C2 - Classical router: TF-IDF + Logistic Regression
# Trained on train split only, scored on held-out test split.
# Everything is logged in MLflow.
# Run: python c2_classical_router.py

import os
import time
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # so it works without opening a window
import matplotlib.pyplot as plt
import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

import config

# default settings for my first (baseline) model
BASE_PARAMS = {
    "ngram_max": 2,          # use single words and word pairs
    "min_df": 2,             # ignore words that appear in only 1 complaint
    "max_features": 50000,
    "C": 1.0,                # regularisation strength (smaller = stronger)
    "class_weight": "none",  # "none" or "balanced"
}


def build_model(params):
    cw = None if params["class_weight"] == "none" else params["class_weight"]
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, params["ngram_max"]),
            min_df=params["min_df"],
            max_features=params["max_features"],
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(C=params["C"], class_weight=cw, max_iter=2000)),
    ])
    return model


def save_confusion_matrix(y_true, y_pred, file_name, title):
    cm = confusion_matrix(y_true, y_pred, labels=config.DESKS)
    # save as csv too, so I can read the numbers
    cm_df = pd.DataFrame(cm, index=config.DESKS, columns=config.DESKS)
    cm_df.to_csv(file_name.replace(".png", ".csv"))

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=config.DESKS).plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(file_name)
    plt.close()
    return cm_df


def train_and_log(params, run_name, train_df, test_df, save_model_as=None, extra_tags=None):
    """Train one model, score it on test, log everything to MLflow."""
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tag("router", "classical")
        if extra_tags:
            for k, v in extra_tags.items():
                mlflow.set_tag(k, v)
        mlflow.log_params(params)
        mlflow.log_param("seed", config.SEED)
        mlflow.log_param("train_rows", len(train_df))
        mlflow.log_param("test_rows", len(test_df))

        model = build_model(params)
        start = time.time()
        model.fit(train_df["narrative"], train_df["desk"])   # train ONLY on train
        train_time = time.time() - start

        preds = model.predict(test_df["narrative"])           # score on held out test
        acc = accuracy_score(test_df["desk"], preds)
        macro_f1 = f1_score(test_df["desk"], preds, average="macro")

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("macro_f1", macro_f1)
        mlflow.log_metric("misroutes_per_1000", (1 - acc) * 1000)
        mlflow.log_metric("train_seconds", train_time)

        # per desk report
        report = classification_report(test_df["desk"], preds, labels=config.DESKS, output_dict=True, zero_division=0)
        for desk in config.DESKS:
            mlflow.log_metric(f"f1_{desk.replace(' ', '_')}", report[desk]["f1-score"])

        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        cm_file = os.path.join(config.RESULTS_DIR, f"cm_{run_name}.png")
        save_confusion_matrix(test_df["desk"], preds, cm_file, f"{run_name} (acc {acc:.3f}, macro-F1 {macro_f1:.3f})")
        mlflow.log_artifact(cm_file)
        mlflow.log_artifact(cm_file.replace(".png", ".csv"))

        report_file = os.path.join(config.RESULTS_DIR, f"report_{run_name}.txt")
        with open(report_file, "w") as f:
            f.write(classification_report(test_df["desk"], preds, labels=config.DESKS, zero_division=0))
        mlflow.log_artifact(report_file)

        if save_model_as:
            joblib.dump(model, save_model_as)

        print(f"{run_name}: accuracy={acc:.4f}  macro_f1={macro_f1:.4f}  ({train_time:.1f}s)")
        return model, preds, acc, macro_f1


if __name__ == "__main__":
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    os.makedirs("models", exist_ok=True)

    model, preds, acc, f1 = train_and_log(
        BASE_PARAMS, "c2_baseline", train_df, test_df, save_model_as="models/c2_baseline.joblib"
    )
    print(open(os.path.join(config.RESULTS_DIR, "report_c2_baseline.txt")).read())

    # save test predictions for error analysis later (B2)
    out = test_df.copy()
    out["predicted"] = preds
    out.to_csv(os.path.join(config.RESULTS_DIR, "c2_test_predictions.csv"), index=False)
