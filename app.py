"""Training and evaluation entry point for the hybrid IDS demo.

This module does two jobs:
1. Train a benign-only anomaly detector pipeline on CIC-IDS CSV exports.
2. Evaluate the saved pipeline on labelled traffic to see how well it flags attacks.

Architecture summary for new contributors:
- The autoencoder learns to reconstruct benign traffic after scaling.
- Reconstruction error becomes a simple anomaly score: high error means "unfamiliar".
- The latent embedding from the autoencoder is fed into a One-Class SVM.
- The OCSVM acts as a second anomaly detector that judges whether latent patterns still
  look like the benign training distribution.

The CLI exposes both stages so artifacts can be trained once and reused by the API.
"""
import argparse
import json
import os
from dataclasses import dataclass
from typing import Iterable, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


def _list_csvs(data_dir: str) -> list[str]:
    # Training/evaluation read every CSV in the provided directory so the caller can
    # point at a dataset folder instead of enumerating files manually.
    csvs: list[str] = []
    for name in os.listdir(data_dir):
        if name.lower().endswith(".csv"):
            csvs.append(os.path.join(data_dir, name))
    csvs.sort()
    return csvs


def _read_many_csvs(
    csv_paths: Iterable[str],
    *,
    rows_per_file: Optional[int],
    seed: int,
) -> pd.DataFrame:
    # CIC-IDS files are large; reading only the first N rows per file keeps it fast and
    # memory-safe for demos and classroom environments.
    #
    # Important limitation:
    # - This takes the first N rows, not a random sample.
    # - That means file ordering can influence the training mix.
    # If later you need a more statistically representative subset, this function is the
    # correct place to switch to chunked or stratified sampling.
    frames: list[pd.DataFrame] = []
    for p in csv_paths:
        if rows_per_file is None:
            df = pd.read_csv(p, low_memory=False)
        else:
            df = pd.read_csv(p, low_memory=False, nrows=rows_per_file)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    # CSV headers in CIC-IDS often contain leading/trailing spaces; strip them once so
    # downstream feature lookup stays stable across files and notebooks.
    df = df.copy()
    df.columns = df.columns.str.strip()

    # Neural models and SVMs cannot handle inf/NaN safely. We replace infinities first,
    # then drop rows with any missing values so train/eval see only numeric clean rows.
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    return df


@dataclass(frozen=True)
class SplitData:
    # X_train: benign-only, scaled training matrix used to fit the anomaly detectors.
    X_train: np.ndarray
    # X_test: mixed benign/attack, scaled test matrix used during evaluation.
    X_test: np.ndarray
    y_test_is_attack: np.ndarray  # 1 if attack, 0 if benign
    scaler: StandardScaler
    # Feature column order must be preserved exactly because inference vectorization
    # depends on this ordering when reconstructing an event into a model input row.
    feature_columns: list[str]


def make_zero_day_split(
    df: pd.DataFrame,
    *,
    benign_label: str,
    holdout_attack_labels: list[str],
    test_size: float,
    seed: int,
) -> SplitData:
    """Create the train/test matrices used by the anomaly pipeline.

    The key design choice is that training uses only benign rows. This mirrors the
    "unknown attack" setting where we do not assume labelled examples for every future
    threat. Optionally, specific attack labels can be excluded from the training pool so
    evaluation better simulates zero-day behavior.
    """
    if "Label" not in df.columns:
        raise ValueError("Expected a 'Label' column in the dataset.")

    labels = df["Label"].astype(str)
    is_benign = labels == benign_label
    is_holdout_attack = labels.isin(holdout_attack_labels) if holdout_attack_labels else pd.Series(False, index=df.index)

    # Training pool excludes explicitly held-out "zero-day" attacks.
    # Those rows never influence scaling, the autoencoder, or the OCSVM.
    df_train_pool = df.loc[~is_holdout_attack].copy()
    # Test pool can include everything, including the held-out attacks, because the goal
    # is to measure whether the final detector reacts to both familiar and unfamiliar
    # malicious behavior.
    df_test_pool = df.copy()

    feature_columns = [c for c in df.columns if c != "Label"]

    # Autoencoder / One-Class SVM training is benign only.
    # This is the central anomaly-detection assumption of the project.
    X_benign = df_train_pool.loc[df_train_pool["Label"].astype(str) == benign_label, feature_columns].to_numpy()
    if len(X_benign) == 0:
        raise ValueError(f"No rows found with benign_label={benign_label!r}.")

    # Test split is sampled from the full pool (benign + attacks) so evaluation reflects
    # the class mix available in the loaded dataset.
    X_all = df_test_pool[feature_columns].to_numpy()
    y_attack = (df_test_pool["Label"].astype(str) != benign_label).to_numpy().astype(int)
    strat = y_attack if len(np.unique(y_attack)) > 1 else None
    _, X_test, _, y_test_is_attack = train_test_split(
        X_all,
        y_attack,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
        stratify=strat,
    )

    # Scale using benign statistics only. This keeps train and inference aligned and
    # avoids attack rows influencing the normalization basis.
    scaler = StandardScaler()
    X_train_benign_s = scaler.fit_transform(X_benign)
    X_test_s = scaler.transform(X_test)

    return SplitData(
        X_train=X_train_benign_s,
        X_test=X_test_s,
        y_test_is_attack=y_test_is_attack,
        scaler=scaler,
        feature_columns=feature_columns,
    )


def build_autoencoder(input_dim: int):
    """Build a small dense autoencoder plus a separate encoder view.

    The encoder shares weights with the full autoencoder. After training:
    - autoencoder: reconstructs the input so we can compute reconstruction error
    - encoder: exposes the latent embedding used by the One-Class SVM
    """
    import tensorflow as tf
    from tensorflow.keras.layers import Dense, Input
    from tensorflow.keras.models import Model

    # The architecture is intentionally compact so it trains quickly on CPU and remains
    # easy to explain in a demo or academic presentation.
    inp = Input(shape=(input_dim,))
    x = Dense(64, activation="relu")(inp)
    x = Dense(32, activation="relu")(x)
    z = Dense(16, activation="relu", name="latent")(x)
    x = Dense(32, activation="relu")(z)
    x = Dense(64, activation="relu")(x)
    out = Dense(input_dim, activation="linear")(x)

    autoencoder = Model(inp, out)
    encoder = Model(inp, z)
    # Mean-squared error is a natural objective here because the model is trying to
    # reproduce the original feature vector as closely as possible.
    autoencoder.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return autoencoder, encoder


def reconstruction_mse(x: np.ndarray, x_hat: np.ndarray) -> np.ndarray:
    # One anomaly score per row. Higher error means the sample was harder for the
    # benign-trained autoencoder to reconstruct faithfully.
    return np.mean((x - x_hat) ** 2, axis=1)


def train(
    *,
    data_dir: str,
    out_dir: str,
    rows_per_file: Optional[int],
    seed: int,
    benign_label: str,
    holdout_attack_labels: list[str],
    epochs: int,
    batch_size: int,
    threshold_percentile: float,
    ocsvm_nu: float,
    ocsvm_gamma: str,
) -> None:
    """Train the hybrid detector and persist every artifact needed for inference."""
    os.makedirs(out_dir, exist_ok=True)

    csvs = _list_csvs(data_dir)
    if not csvs:
        raise ValueError(f"No .csv files found in {data_dir!r}")

    df = _read_many_csvs(csvs, rows_per_file=rows_per_file, seed=seed)
    df = _clean_df(df)

    split = make_zero_day_split(
        df,
        benign_label=benign_label,
        holdout_attack_labels=holdout_attack_labels,
        test_size=0.2,
        seed=seed,
    )

    autoencoder, encoder = build_autoencoder(split.X_train.shape[1])
    autoencoder.fit(
        split.X_train,
        split.X_train,
        # Validation split gives a quick sanity signal during training without requiring
        # a separate externally-managed benign validation set for this demo pipeline.
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=1,
    )

    # Threshold computed from benign reconstruction errors (train set).
    # Example: percentile=95 means roughly the top 5% most poorly reconstructed benign
    # samples will be treated as anomalous by the reconstruction branch.
    train_recon = autoencoder.predict(split.X_train, verbose=0)
    train_mse = reconstruction_mse(split.X_train, train_recon)
    threshold = float(np.percentile(train_mse, threshold_percentile))

    # Train One-Class SVM on latent features instead of raw features.
    # The latent space is lower-dimensional and should capture the structure learned by
    # the autoencoder, which often makes the OCSVM easier to fit robustly.
    z_train = encoder.predict(split.X_train, verbose=0)
    ocsvm = OneClassSVM(kernel="rbf", nu=ocsvm_nu, gamma=ocsvm_gamma)
    ocsvm.fit(z_train)

    # Save every artifact required by online inference. The API layer loads these files
    # directly and never retrains.
    autoencoder.save(os.path.join(out_dir, "autoencoder.keras"))
    joblib.dump(ocsvm, os.path.join(out_dir, "ocsvm.joblib"))
    joblib.dump(split.scaler, os.path.join(out_dir, "scaler.joblib"))

    # meta.json is the contract between training and inference:
    # - feature ordering
    # - benign label semantics
    # - thresholds/hyperparameters
    meta = {
        "benign_label": benign_label,
        "holdout_attack_labels": holdout_attack_labels,
        "rows_per_file": rows_per_file,
        "seed": seed,
        "threshold_percentile": threshold_percentile,
        "recon_threshold": threshold,
        "ocsvm_nu": ocsvm_nu,
        "ocsvm_gamma": ocsvm_gamma,
        "feature_columns": split.feature_columns,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved models to: {out_dir}")
    print(f"Reconstruction threshold (percentile {threshold_percentile}): {threshold:.6f}")


def evaluate(*, data_dir: str, model_dir: str, rows_per_file: Optional[int], seed: int) -> None:
    """Load saved artifacts and print labelled evaluation metrics."""
    import tensorflow as tf

    with open(os.path.join(model_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    benign_label = meta["benign_label"]
    feature_columns = meta["feature_columns"]
    recon_threshold = float(meta["recon_threshold"])

    scaler: StandardScaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
    ocsvm: OneClassSVM = joblib.load(os.path.join(model_dir, "ocsvm.joblib"))
    autoencoder = tf.keras.models.load_model(os.path.join(model_dir, "autoencoder.keras"))
    encoder = tf.keras.Model(autoencoder.input, autoencoder.get_layer("latent").output)

    csvs = _list_csvs(data_dir)
    if not csvs:
        raise ValueError(f"No .csv files found in {data_dir!r}")

    df = _read_many_csvs(csvs, rows_per_file=rows_per_file, seed=seed)
    df = _clean_df(df)

    if "Label" not in df.columns:
        raise ValueError("Expected a 'Label' column in the dataset.")

    if any(c not in df.columns for c in feature_columns):
        missing = [c for c in feature_columns if c not in df.columns]
        raise ValueError(f"Missing expected feature columns: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    X = df[feature_columns].to_numpy()
    y_is_attack = (df["Label"].astype(str) != benign_label).to_numpy().astype(int)

    # Apply the exact scaler learned during training so the feature distribution seen by
    # evaluation matches the one expected by the models.
    Xs = scaler.transform(X)

    recon = autoencoder.predict(Xs, verbose=0)
    mse = reconstruction_mse(Xs, recon)
    pred_recon_attack = (mse > recon_threshold).astype(int)

    z = encoder.predict(Xs, verbose=0)
    # OneClassSVM returns +1 for inliers (benign-like), -1 for outliers (attack-like).
    # We convert that into a conventional 1=attack, 0=benign label for reporting.
    oc_pred = ocsvm.predict(z)
    pred_ocsvm_attack = (oc_pred == -1).astype(int)

    # Scores for AUC must follow the convention "larger score => more likely attack".
    # - recon mse already fits that convention
    # - OCSVM decision_function does not, so we negate it
    oc_scores = -ocsvm.decision_function(z)

    def _safe_auc(y: np.ndarray, score: np.ndarray) -> Optional[float]:
        if len(np.unique(y)) < 2:
            return None
        return float(roc_auc_score(y, score))

    print("### Reconstruction-threshold detector")
    print(classification_report(y_is_attack, pred_recon_attack, target_names=["benign", "attack"], zero_division=0))
    auc1 = _safe_auc(y_is_attack, mse)
    if auc1 is not None:
        print(f"ROC-AUC: {auc1:.4f}")

    print("\n### Latent One-Class SVM detector")
    print(classification_report(y_is_attack, pred_ocsvm_attack, target_names=["benign", "attack"], zero_division=0))
    auc2 = _safe_auc(y_is_attack, oc_scores)
    if auc2 is not None:
        print(f"ROC-AUC: {auc2:.4f}")


def main() -> None:
    # The CLI intentionally separates `train` and `eval` so users can retrain artifacts
    # independently from later benchmarking or demo runs.
    p = argparse.ArgumentParser(description="Zero-day anomaly detection with Autoencoder + One-Class SVM (CIC-IDS CSVs).")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train models and save artifacts.")
    p_train.add_argument("--data-dir", default=".", help="Directory containing CSV files.")
    p_train.add_argument("--out-dir", default="artifacts", help="Output directory for saved models.")
    p_train.add_argument("--rows-per-file", type=int, default=20000, help="Sample this many rows per CSV (None = full file).")
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--benign-label", default="BENIGN")
    p_train.add_argument(
        "--holdout-attack-labels",
        default="",
        help="Comma-separated attack labels to treat as 'zero-day' (kept out of train pool).",
    )
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--batch-size", type=int, default=256)
    p_train.add_argument("--threshold-percentile", type=float, default=95.0)
    p_train.add_argument("--ocsvm-nu", type=float, default=0.05)
    p_train.add_argument("--ocsvm-gamma", default="scale")

    p_eval = sub.add_parser("eval", help="Evaluate saved models on CSVs.")
    p_eval.add_argument("--data-dir", default=".", help="Directory containing CSV files.")
    p_eval.add_argument("--model-dir", default="artifacts", help="Directory containing saved models.")
    p_eval.add_argument("--rows-per-file", type=int, default=20000, help="Sample this many rows per CSV (None = full file).")
    p_eval.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    if args.cmd == "train":
        holdout = [s.strip() for s in args.holdout_attack_labels.split(",") if s.strip()]
        train(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            rows_per_file=args.rows_per_file,
            seed=args.seed,
            benign_label=args.benign_label,
            holdout_attack_labels=holdout,
            epochs=args.epochs,
            batch_size=args.batch_size,
            threshold_percentile=args.threshold_percentile,
            ocsvm_nu=args.ocsvm_nu,
            ocsvm_gamma=args.ocsvm_gamma,
        )
    else:
        evaluate(data_dir=args.data_dir, model_dir=args.model_dir, rows_per_file=args.rows_per_file, seed=args.seed)


if __name__ == "__main__":
    main()
