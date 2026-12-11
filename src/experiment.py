"""
Experiment Runner
-----------------
Four experiments:

  1. Baseline benchmark: clean test data, all three detectors
  2. Evasion curves: AUC-ROC and detection rate vs. perturbation strength
  3. Attack-class breakdown: per-detector, per-attack-class F1
  4. Training size sensitivity: how performance scales with n_train

Protocol
--------
The 800 normal training samples are split into a fit set (640) and a
validation set (160). Each detector is fit on the fit set only. Its decision
threshold is set on the validation set so that about TARGET_FPR of normal
validation traffic is flagged. No test labels are used to choose thresholds.
The same fixed threshold is then used for every test and evasion metric.

Run: python src/experiment.py
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score

from data_gen import (
    build_dataset, FEATURE_COLS,
    perturb_gaussian, perturb_feature_mask,
    perturb_mimicry, perturb_low_and_slow
)
from detectors import build_detectors, IsolationForestDetector

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TARGET_FPR = 0.05
VAL_FRACTION = 0.2
SPLIT_SEED = 42


def get_arrays(dataset: dict):
    """Return fit, validation and test arrays. Validation is normal-only."""
    train  = dataset["train_normal"]
    test   = dataset["test_set"]
    X_all  = train[FEATURE_COLS].values.astype(float)
    rng    = np.random.default_rng(SPLIT_SEED)
    idx    = rng.permutation(len(X_all))
    n_val  = int(len(X_all) * VAL_FRACTION)
    X_val  = X_all[idx[:n_val]]
    X_fit  = X_all[idx[n_val:]]
    X_te   = test[FEATURE_COLS].values.astype(float)
    y_te   = np.asarray(dataset["test_labels"])
    labels = np.asarray(dataset["attack_labels"], dtype=object)
    return X_fit, X_val, X_te, y_te, labels


def fit_and_threshold(det, X_fit, X_val):
    """Fit on normal data, then set the threshold on held-out normal data."""
    det.fit(X_fit)
    return det.threshold_for_fpr(X_val, TARGET_FPR)


# ---------------------------------------------------------------------------
# Experiment 1 — Baseline benchmark
# ---------------------------------------------------------------------------

def run_baseline(dataset: dict) -> list[dict]:
    print("\n" + "="*60)
    print("EXPERIMENT 1: Baseline Benchmark (Clean Data)")
    print("="*60)

    X_fit, X_val, X_te, y_te, _ = get_arrays(dataset)
    results = []

    for det in build_detectors():
        print(f"\n  Training {det.name}...")
        t = fit_and_threshold(det, X_fit, X_val)
        metrics = det.evaluate(X_te, y_te, threshold=t)
        metrics["threshold"] = round(t, 4)
        metrics["threshold_method"] = f"validation normal data, target FPR {TARGET_FPR}"
        results.append(metrics)

        print(f"    AUC-ROC    : {metrics['auc_roc']:.4f}")
        print(f"    Avg Prec   : {metrics['avg_precision']:.4f}")
        print(f"    F1 (anom)  : {metrics['f1_anomaly']:.4f}")
        print(f"    Recall     : {metrics['recall_anomaly']:.4f}")
        print(f"    Precision  : {metrics['precision_anomaly']:.4f}")
        print(f"    Accuracy   : {metrics['accuracy']:.4f}")

    with open(RESULTS_DIR / "baseline.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


# ---------------------------------------------------------------------------
# Experiment 2: Evasion curves
# ---------------------------------------------------------------------------

def run_evasion_curves(dataset: dict) -> dict:
    print("\n" + "="*60)
    print("EXPERIMENT 2: Evasion Curves (Adversarial Perturbation)")
    print("="*60)

    X_fit, X_val, X_te, y_te, _ = get_arrays(dataset)
    anomaly_mask = y_te == 1
    X_te_normal  = X_te[~anomaly_mask]
    X_te_anomaly = X_te[anomaly_mask]

    # Train all detectors once on clean data; thresholds fixed from validation
    detectors = build_detectors()
    thresholds = {}
    for det in detectors:
        thresholds[det.name] = fit_and_threshold(det, X_fit, X_val)

    perturbation_configs = {
        "gaussian_noise": {
            "fn": perturb_gaussian,
            "levels": [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
            "label": "Noise ε"
        },
        "feature_masking": {
            "fn": perturb_feature_mask,
            "levels": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            "label": "Mask fraction"
        },
        "mimicry": {
            "fn": None,  # needs normal centroid
            "levels": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            "label": "Mimicry α"
        },
        "low_and_slow": {
            "fn": perturb_low_and_slow,
            "levels": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            "label": "Intensity"
        },
    }

    all_curves = {}

    for ptype, config in perturbation_configs.items():
        print(f"\n  Perturbation: {ptype}")
        curves = {det.name: [] for det in detectors}

        for level in config["levels"]:
            # Apply perturbation to anomaly samples only
            if ptype == "gaussian_noise":
                X_anom_p = perturb_gaussian(X_te_anomaly, epsilon=level)
            elif ptype == "feature_masking":
                X_anom_p = perturb_feature_mask(X_te_anomaly, mask_fraction=level)
            elif ptype == "mimicry":
                X_anom_p = perturb_mimicry(X_te_anomaly, X_te_normal, alpha=level)
            elif ptype == "low_and_slow":
                X_anom_p = perturb_low_and_slow(X_te_anomaly, intensity=level)

            # Rebuild full test set with perturbed anomalies
            X_eval = np.vstack([X_te_normal, X_anom_p])
            y_eval = np.concatenate([np.zeros(len(X_te_normal)),
                                     np.ones(len(X_anom_p))])

            for det in detectors:
                t = thresholds[det.name]
                m = det.evaluate(X_eval, y_eval, threshold=t)
                auc = m["auc_roc"]
                curves[det.name].append({
                    "level": level,
                    "auc_roc": round(auc, 4),
                    "f1_anomaly": m["f1_anomaly"],
                    "recall_anomaly": m["recall_anomaly"],
                    # Share of perturbed attack samples flagged at the
                    # fixed validation threshold (same as recall here).
                    "detection_rate": round(
                        float(np.mean(det.score(X_anom_p) >= t)), 4
                    )
                })
                print(f"    {det.name:<22} ε={level:.2f}  "
                      f"AUC={auc:.4f}  F1={m['f1_anomaly']:.4f}  "
                      f"DR={curves[det.name][-1]['detection_rate']:.2%}")

        all_curves[ptype] = {
            "label": config["label"],
            "levels": config["levels"],
            "curves": curves
        }

    with open(RESULTS_DIR / "evasion_curves.json", "w") as f:
        json.dump(all_curves, f, indent=2)
    return all_curves


# ---------------------------------------------------------------------------
# Experiment 3 — Attack-class breakdown
# ---------------------------------------------------------------------------

def run_attack_breakdown(dataset: dict) -> list[dict]:
    print("\n" + "="*60)
    print("EXPERIMENT 3: Per-Detector, Per-Attack-Class Breakdown")
    print("="*60)

    X_fit, X_val, X_te, y_te, attack_labels = get_arrays(dataset)
    attack_classes = ["port_scan", "dos", "exfiltration", "brute_force"]

    detectors = build_detectors()
    thresholds = {det.name: fit_and_threshold(det, X_fit, X_val)
                  for det in detectors}

    normal_mask = y_te == 0
    results = []

    for det in detectors:
        scores = det.score(X_te)
        t = thresholds[det.name]

        for attack in attack_classes:
            attack_mask = attack_labels == attack
            eval_mask   = normal_mask | attack_mask

            X_eval  = X_te[eval_mask]
            y_eval  = y_te[eval_mask]
            s_eval  = scores[eval_mask]

            if y_eval.sum() == 0:
                continue

            preds = (s_eval >= t).astype(int)
            tp  = int(((preds == 1) & (y_eval == 1)).sum())
            fp  = int(((preds == 1) & (y_eval == 0)).sum())
            fn  = int(((preds == 0) & (y_eval == 1)).sum())
            prec = tp / (tp + fp + 1e-10)
            rec  = tp / (tp + fn + 1e-10)
            f1   = 2 * prec * rec / (prec + rec + 1e-10)

            try:
                auc = roc_auc_score(y_eval, s_eval)
            except Exception:
                auc = 0.0

            row = {
                "detector": det.name,
                "attack_class": attack,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "auc_roc": round(auc, 4),
                "n_attack": int(attack_mask.sum()),
            }
            results.append(row)
            print(f"  {det.name:<22} vs {attack:<18} "
                  f"F1={f1:.4f}  AUC={auc:.4f}  Recall={rec:.4f}")

    with open(RESULTS_DIR / "attack_breakdown.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


# ---------------------------------------------------------------------------
# Experiment 4 — Training size sensitivity
# ---------------------------------------------------------------------------

def run_training_size_sensitivity(dataset: dict) -> list[dict]:
    print("\n" + "="*60)
    print("EXPERIMENT 4: Training Size Sensitivity")
    print("="*60)

    X_fit_full, X_val, X_te, y_te, _ = get_arrays(dataset)

    fractions = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    results = []

    for frac in fractions:
        n = max(10, int(len(X_fit_full) * frac))
        X_tr_sub = X_fit_full[:n]

        for det in build_detectors():
            t = fit_and_threshold(det, X_tr_sub, X_val)
            m = det.evaluate(X_te, y_te, threshold=t)

            row = {
                "detector": det.name,
                "train_fraction": frac,
                "n_train": n,
                "auc_roc": m["auc_roc"],
                "f1_anomaly": m["f1_anomaly"],
                "recall_anomaly": m["recall_anomaly"],
            }
            results.append(row)
            print(f"  {det.name:<22} n={n:<5}  "
                  f"AUC={m['auc_roc']:.4f}  F1={m['f1_anomaly']:.4f}")

    with open(RESULTS_DIR / "training_size.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def generate_summary(baseline: list[dict]):
    summary = {}
    for m in baseline:
        summary[m["detector"]] = {
            "auc_roc": m["auc_roc"],
            "avg_precision": m["avg_precision"],
            "f1_anomaly": m["f1_anomaly"],
            "recall_anomaly": m["recall_anomaly"],
            "precision_anomaly": m["precision_anomaly"],
            "accuracy": m["accuracy"],
        }

    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "="*60)
    print("BASELINE SUMMARY TABLE")
    print("="*60)
    header = f"{'Detector':<22} {'AUC-ROC':>8} {'Avg-P':>8} {'F1':>8} {'Recall':>8} {'Prec':>8} {'Acc':>8}"
    print(header)
    print("-" * len(header))
    for det, m in summary.items():
        print(f"{det:<22} {m['auc_roc']:>8.4f} {m['avg_precision']:>8.4f} "
              f"{m['f1_anomaly']:>8.4f} {m['recall_anomaly']:>8.4f} "
              f"{m['precision_anomaly']:>8.4f} {m['accuracy']:>8.4f}")

    return summary


if __name__ == "__main__":
    print("Building dataset...")
    dataset = build_dataset(
        n_normal_train=800, n_normal_test=200, n_anomaly_each=75
    )

    baseline   = run_baseline(dataset)
    evasion    = run_evasion_curves(dataset)
    breakdown  = run_attack_breakdown(dataset)
    train_size = run_training_size_sensitivity(dataset)
    summary    = generate_summary(baseline)

    print("\n[Done] All results saved to /results")
