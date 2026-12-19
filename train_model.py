"""
LANDSAFE AI - Random Forest Training & F1 Score Evaluation
Evaluates landslide likelihood prediction using 5-fold Stratified CV F1 score
and a 25% stratified holdout test set.
"""
import json
import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
)

DATA_PATH = "data/landsafe_ai_training_set.csv"
MODEL_PATH = "model.pkl"
METRICS_PATH = "model_metrics.json"


def train():
    df = pd.read_csv(DATA_PATH)
    drop_cols = [
        "event_id", "location_id", "location_name",
        "state", "date", "data_source", "landslide_occurred"
    ]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df["landslide_occurred"]

    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    clf = Pipeline([
        ("prep", preprocessor),
        ("rf", RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        ))
    ])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(clf, X, y, cv=skf, scoring="f1")
    cv_acc = cross_val_score(clf, X, y, cv=skf, scoring="accuracy")
    cv_prec = cross_val_score(clf, X, y, cv=skf, scoring="precision")
    cv_rec = cross_val_score(clf, X, y, cv=skf, scoring="recall")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    metrics = {
        "model": "RandomForestClassifier (n_estimators=200, class_weight='balanced')",
        "dataset_rows": int(len(df)),
        "target_distribution": {
            "landslide_1": int(y.sum()),
            "no_landslide_0": int((y == 0).sum())
        },
        "cv_5fold": {
            "f1_mean": round(float(cv_f1.mean()), 4),
            "f1_std": round(float(cv_f1.std()), 4),
            "f1_per_fold": [round(float(v), 4) for v in cv_f1],
            "accuracy_mean": round(float(cv_acc.mean()), 4),
            "precision_mean": round(float(cv_prec.mean()), 4),
            "recall_mean": round(float(cv_rec.mean()), 4)
        },
        "holdout_test_25pct": {
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
        }
    }

    clf.fit(X, y)
    joblib.dump(clf, MODEL_PATH)

    ohe_features = clf.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols).tolist()
    all_features = num_cols + ohe_features
    importances = clf.named_steps["rf"].feature_importances_
    feat_imp = sorted(zip(all_features, importances), key=lambda x: x[1], reverse=True)
    metrics["top_features"] = [
        {"feature": f, "importance": round(float(i), 4)} for f, i in feat_imp[:10]
    ]

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")
    print(f"5-Fold CV F1 Score: {metrics['cv_5fold']['f1_mean']}")
    print(f"Holdout Test F1 Score: {metrics['holdout_test_25pct']['f1_score']}")


if __name__ == "__main__":
    train()
