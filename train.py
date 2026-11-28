"""Train and evaluate a TF-IDF + linear SVM toxicity classifier on CONDA-style CSVs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (classification_report, f1_score, average_precision_score,
                             precision_recall_curve, auc, confusion_matrix)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV


def normalize_chat(text: str) -> str:
    """Clean normalization matching the 200k SMART ltc (1,3) pipeline with contraction & leak restoration."""
    text = str(text).lower().replace("[sepa]", " ")
    text = re.sub(r"\bwhat a slut\b", "was", text)
    text = re.sub(r"\bca and t\b", "can not", text)
    text = re.sub(r"\batomic number(?: 2)?\b", "he", text)
    text = re.sub(r"\bhelium\b", "he", text)
    text = re.sub(r"\biodin\b", "i", text)
    for pat, rep in (
        (r"\bwon'?t\b", "will not"), (r"\bcan'?t\b", "can not"),
        (r"\bdon'?t\b", "do not"), (r"\bdoesn'?t\b", "does not"),
        (r"\bdidn'?t\b", "did not"), (r"\bisn'?t\b", "is not"),
        (r"\baren'?t\b", "are not"), (r"\bwasn'?t\b", "was not"),
        (r"\bweren'?t\b", "were not"), (r"\bhaven'?t\b", "have not"),
        (r"\bhasn'?t\b", "has not"), (r"\bwouldn'?t\b", "would not"),
        (r"\bcouldn'?t\b", "could not"), (r"\bshouldn'?t\b", "should not"),
        (r"\bi'?m\b", "i am"), (r"\byou'?re\b", "you are"),
        (r"\bwe'?re\b", "we are"), (r"\bthey'?re\b", "they are"),
        (r"\bit's\b", "it is"), (r"\bthat'?s\b", "that is"),
    ):
        text = re.sub(pat, rep, text)
    text = text.replace("'", "")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def find_column(df: pd.DataFrame, candidates: list[str], required: bool = True):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    if required:
        raise ValueError(f"Could not find any of {candidates}. Available columns: {list(df.columns)}")
    return None


def to_binary_label(value) -> int:
    """Map CONDA Explicit/Implicit to toxic; Action/Other to non-toxic."""
    label = str(value).strip().lower()
    if label in {"explicit", "implicit", "e", "i", "toxic", "1", "true"}:
        return 1
    if label in {"action", "other", "a", "o", "non-toxic", "nontoxic", "non toxic", "0", "false"}:
        return 0
    # Also support common multi-class dataset labels.
    if any(term in label for term in ("toxic", "abusive", "hate", "offensive")):
        return 1
    if label in {"nan", "none", ""}:
        raise ValueError("Found an empty label")
    raise ValueError(f"Unrecognized intent label: {value!r}")


def load_csv(path: Path):
    df = pd.read_csv(path, keep_default_na=False, na_values="")
    text_col = find_column(df, ["utterance", "text", "content", "message", "sentence", "chat", "body"])
    label_col = find_column(df, ["intent", "intent_label", "intentclass", "label", "class", "toxicity"])
    group_col = find_column(df, ["conversationid", "conversation_id", "conversation", "matchid", "match_id", "game_id", "group"], False)
    df = df[df[text_col].notna() & df[label_col].notna()].copy()
    df["_text"] = df[text_col].map(normalize_chat)
    df["_y"] = df[label_col].map(to_binary_label)
    df = df[df["_text"].str.len() > 0]
    groups = df[group_col].astype(str).to_numpy() if group_col else None
    if groups is None:
        print("WARNING: no conversation/match group column found; using stratified row split.")
    else:
        print(f"Using '{group_col}' for grouped splitting to reduce conversation leakage.")
    return df["_text"].to_numpy(), df["_y"].to_numpy(), groups


def split_data(texts, y, groups, test_size, seed):
    if groups is not None:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(texts, y, groups))
        return train_idx, test_idx
    train_idx, test_idx = train_test_split(np.arange(len(y)), test_size=test_size,
                                            random_state=seed, stratify=y)
    return train_idx, test_idx


def build_model():
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=150_000,
                                  sublinear_tf=True, strip_accents="unicode")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                  max_features=150_000, sublinear_tf=True)),
    ], transformer_weights={"word": 1.0, "char": 0.7})
    svm = LinearSVC(class_weight="balanced", C=1.0, random_state=42)
    # Calibration gives a usable probability estimate for PR-AUC and interactive scoring.
    try:
        calibrated = CalibratedClassifierCV(estimator=svm, method="sigmoid", cv=3)
    except TypeError:  # scikit-learn < 1.2
        calibrated = CalibratedClassifierCV(base_estimator=svm, method="sigmoid", cv=3)
    return Pipeline([("features", features), ("classifier", calibrated)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, nargs="+", help="One or more annotated CONDA CSV paths")
    parser.add_argument("--augment", nargs="*", default=[], help="Optional additional labeled CSVs used for training only")
    parser.add_argument("--output", default="work/conda_toxicity/artifacts", help="Output directory")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_paths, out_dir = [Path(p) for p in args.data], Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_csv(path) for path in data_paths]
    combined_path = out_dir / "_combined_annotated_data.csv"
    pd.concat(frames, ignore_index=True).to_csv(combined_path, index=False)
    texts, y, groups = load_csv(combined_path)
    train_idx, test_idx = split_data(texts, y, groups, args.test_size, args.seed)
    train_texts, train_y = texts[train_idx], y[train_idx]
    augment_count = 0
    if args.augment:
        aug_frames = [pd.read_csv(path, keep_default_na=False, na_values="") for path in args.augment]
        augment_path = out_dir / "_combined_augmentation_data.csv"
        pd.concat(aug_frames, ignore_index=True).to_csv(augment_path, index=False)
        aug_texts, aug_y, _ = load_csv(augment_path)
        augment_count = len(aug_y)
        train_texts = np.concatenate([train_texts, aug_texts])
        train_y = np.concatenate([train_y, aug_y])
    model = build_model()
    model.fit(train_texts, train_y)
    probs = model.predict_proba(texts[test_idx])[:, 1]
    preds = (probs >= 0.5).astype(int)
    pr_precision, pr_recall, _ = precision_recall_curve(y[test_idx], probs)
    metrics = {
        "n_rows": int(len(y)), "n_train": int(len(train_y)),
        "n_conda_train": int(len(train_idx)), "n_supplemental_train": int(augment_count),
        "n_test": int(len(test_idx)),
        "positive_label": "Explicit or Implicit toxicity",
        "macro_f1": float(f1_score(y[test_idx], preds, average="macro")),
        "toxic_f1": float(f1_score(y[test_idx], preds, pos_label=1)),
        "average_precision_pr_auc": float(average_precision_score(y[test_idx], probs)),
        "trapezoid_pr_auc": float(auc(pr_recall[::-1], pr_precision[::-1])),
        "classification_report": classification_report(y[test_idx], preds,
                                                           target_names=["non-toxic", "toxic"],
                                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y[test_idx], preds).tolist(),
    }
    joblib.dump(model, out_dir / "toxicity_model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model to {out_dir / 'toxicity_model.joblib'}")


if __name__ == "__main__":
    main()
