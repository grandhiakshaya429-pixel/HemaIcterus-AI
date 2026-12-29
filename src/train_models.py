"""Train and evaluate all 4 AI models (Eye Anemia, Eye Jaundice, Lab Anemia, Lab Jaundice) on real datasets."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eye_features import extract_eye_feature_vector_and_diagnostics, load_eye_image_rgb


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
MODELS_DIR = ROOT_DIR / "models"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _evaluate_binary(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(auc, 4),
        "sensitivity_recall": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "support": int(len(y_true)),
    }


def train_lab_anemia_model() -> dict[str, Any]:
    print("\n=== Training Lab Report Anemia Model (anemia_cbc.csv) ===", flush=True)
    df = pd.read_csv(RAW_DIR / "anemia_cbc.csv")
    feature_cols = ["Gender", "Hemoglobin", "MCH", "MCHC", "MCV"]
    X = df[feature_cols].copy()
    y = df["Result"].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                VotingClassifier(
                    estimators=[
                        ("hgb", HistGradientBoostingClassifier(max_depth=5, random_state=42)),
                        ("rf", RandomForestClassifier(n_estimators=200, random_state=42)),
                        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
                    ],
                    voting="soft",
                ),
            ),
        ]
    )

    cv_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    metrics = _evaluate_binary(y_test, probs)
    metrics["cv_roc_auc_mean"] = round(float(cv_auc.mean()), 4)
    metrics["train_samples"] = int(len(X_train))
    metrics["test_samples"] = int(len(X_test))
    metrics["features"] = feature_cols

    joblib.dump({"pipeline": model, "features": feature_cols}, MODELS_DIR / "lab_anemia_model.joblib")
    print(f"[OK] Lab Anemia test metrics: {metrics}", flush=True)
    return metrics


def train_lab_jaundice_model() -> dict[str, Any]:
    print("\n=== Training Lab Report Jaundice / LFT Model (UCI ILPD) ===", flush=True)
    df = pd.read_csv(RAW_DIR / "indian_liver_patient.csv")
    df["Gender_Num"] = df["Gender"].astype(str).str.strip().str.lower().map({"male": 1.0, "female": 0.0}).fillna(0.5)
    # In UCI ILPD, Dataset=1 is liver disease patient, Dataset=2 is healthy control
    y = (df["Dataset"].astype(int) == 1).astype(int).to_numpy()

    feature_cols = [
        "Age",
        "Gender_Num",
        "Total_Bilirubin",
        "Direct_Bilirubin",
        "Alkaline_Phosphotase",
        "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase",
        "Total_Protiens",
        "Albumin",
        "Albumin_and_Globulin_Ratio",
    ]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                VotingClassifier(
                    estimators=[
                        ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42)),
                        ("hgb", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, random_state=42)),
                        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
                    ],
                    voting="soft",
                ),
            ),
        ]
    )

    cv_auc = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    metrics = _evaluate_binary(y_test, probs)
    metrics["cv_roc_auc_mean"] = round(float(cv_auc.mean()), 4)
    metrics["train_samples"] = int(len(X_train))
    metrics["test_samples"] = int(len(X_test))
    metrics["features"] = feature_cols

    joblib.dump({"pipeline": model, "features": feature_cols}, MODELS_DIR / "lab_jaundice_model.joblib")
    print(f"[OK] Lab Jaundice/LFT test metrics: {metrics}", flush=True)
    return metrics


def _collect_labeled_images(split_dir: Path, pos_keywords: tuple[str, ...], neg_keywords: tuple[str, ...]) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    if not split_dir.exists():
        return items
    for path in sorted(split_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        parent_name = path.parent.name.lower()
        if any(k in parent_name for k in neg_keywords):
            items.append((path, 0))
        elif any(k in parent_name for k in pos_keywords):
            items.append((path, 1))
    return items


def _extract_features_batch(items: list[tuple[Path, int]], augment_flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    for path, label in items:
        try:
            vec, _ = extract_eye_feature_vector_and_diagnostics(path)
            X_list.append(vec)
            y_list.append(label)
            if augment_flip:
                rgb = load_eye_image_rgb(path)
                flipped = cv2.flip(rgb, 1)
                _, buf = cv2.imencode(".png", cv2.cvtColor(flipped, cv2.COLOR_RGB2BGR))
                vec_f, _ = extract_eye_feature_vector_and_diagnostics(buf.tobytes())
                X_list.append(vec_f)
                y_list.append(label)
        except Exception as exc:
            print(f"[WARN] Skipping {path}: {exc}", flush=True)
    return np.vstack(X_list), np.asarray(y_list, dtype=int)


def _build_vision_classifier() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                VotingClassifier(
                    estimators=[
                        ("et", ExtraTreesClassifier(n_estimators=400, class_weight="balanced", random_state=42)),
                        ("hgb", HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200, random_state=42)),
                        ("svc", SVC(kernel="rbf", C=2.0, probability=True, class_weight="balanced", random_state=42)),
                        ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, early_stopping=True, random_state=42)),
                    ],
                    voting="soft",
                ),
            ),
        ]
    )


def train_eye_jaundice_model() -> dict[str, Any]:
    print("\n=== Training Eye Sclera Jaundice Model (Bleachcarte/Jaundice_Dataset) ===", flush=True)
    base = RAW_DIR / "hf_jaundice_eyes"
    train_items = _collect_labeled_images(base / "train", ("jaundice",), ("healthy", "normal"))
    test_items = _collect_labeled_images(base / "test", ("jaundice",), ("healthy", "normal"))

    print(f"[INFO] Jaundice images: train={len(train_items)}, test={len(test_items)}", flush=True)
    X_train, y_train = _extract_features_batch(train_items, augment_flip=True)
    X_test, y_test = _extract_features_batch(test_items, augment_flip=False)

    # CV on unaugmented train items
    X_train_raw, y_train_raw = _extract_features_batch(train_items, augment_flip=False)
    cv_model = _build_vision_classifier()
    cv_auc = cross_val_score(cv_model, X_train_raw, y_train_raw, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="roc_auc")

    model = _build_vision_classifier()
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    metrics = _evaluate_binary(y_test, probs)
    metrics["cv_roc_auc_mean"] = round(float(cv_auc.mean()), 4)
    metrics["train_images"] = int(len(train_items))
    metrics["test_images"] = int(len(test_items))

    joblib.dump({"pipeline": model, "feature_dim": int(X_train.shape[1])}, MODELS_DIR / "eye_jaundice_model.joblib")
    print(f"[OK] Eye Jaundice test metrics: {metrics}", flush=True)
    return metrics


def train_eye_anemia_model() -> dict[str, Any]:
    print("\n=== Training Eye Conjunctiva Anemia Model (Yahaira/anemia-eyes) ===", flush=True)
    base = RAW_DIR / "hf_anemia_eyes"
    train_items = _collect_labeled_images(base / "train", ("anemia",), ("noanemia", "non-anemic", "normal", "healthy"))
    val_items = _collect_labeled_images(base / "validation", ("anemia",), ("noanemia", "non-anemic", "normal", "healthy"))
    test_items = _collect_labeled_images(base / "test", ("anemia",), ("noanemia", "non-anemic", "normal", "healthy"))

    combined_train = train_items + val_items
    print(
        f"[INFO] Anemia eye images: train={len(train_items)}, val={len(val_items)}, test={len(test_items)}",
        flush=True,
    )
    if not combined_train or not test_items:
        raise RuntimeError(f"Unexpected folder structure in {base}: found train={len(train_items)}, test={len(test_items)}")

    X_train, y_train = _extract_features_batch(combined_train, augment_flip=True)
    X_test, y_test = _extract_features_batch(test_items, augment_flip=False)

    X_train_raw, y_train_raw = _extract_features_batch(combined_train, augment_flip=False)
    cv_model = _build_vision_classifier()
    cv_auc = cross_val_score(cv_model, X_train_raw, y_train_raw, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="roc_auc")

    model = _build_vision_classifier()
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)[:, 1]
    metrics = _evaluate_binary(y_test, probs)
    metrics["cv_roc_auc_mean"] = round(float(cv_auc.mean()), 4)
    metrics["train_val_images"] = int(len(combined_train))
    metrics["test_images"] = int(len(test_items))

    joblib.dump({"pipeline": model, "feature_dim": int(X_train.shape[1])}, MODELS_DIR / "eye_anemia_model.joblib")
    print(f"[OK] Eye Anemia test metrics: {metrics}", flush=True)
    return metrics


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "lab_anemia": train_lab_anemia_model(),
        "lab_jaundice": train_lab_jaundice_model(),
        "eye_jaundice": train_eye_jaundice_model(),
        "eye_anemia": train_eye_anemia_model(),
    }
    out_path = MODELS_DIR / "training_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n[DONE] All 4 models trained and metrics saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
