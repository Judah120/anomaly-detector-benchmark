"""
Data Generator
--------------
Generates a synthetic network traffic dataset for anomaly detection
benchmarking. Features are modelled on NSL-KDD / CICIDS2017 distributions
but are fully synthetic — no licence restrictions.

Normal traffic:
  - TCP connection features (duration, bytes, packets)
  - Protocol distributions matching real network baselines
  - Statistical features: mean, std, ratios

Anomaly classes injected:
  1. Port scans (high connection count, low bytes)
  2. DoS (high packet rate, short duration)
  3. Data exfiltration (high bytes, unusual hours)
  4. Brute force (repeated failed auth signals)

Adversarial variants:
  - Gaussian noise perturbation (weak, moderate, strong)
  - Feature masking (zero-out key features)
  - Mimicry attack (shift anomaly distribution toward normal centroid)
  - Low-and-slow (reduce anomaly intensity to blend with normal)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json

RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Normal traffic generator
# ---------------------------------------------------------------------------

def generate_normal(n: int = 1000) -> pd.DataFrame:
    records = []
    for _ in range(n):
        duration      = RNG.exponential(scale=5.0)
        src_bytes     = RNG.lognormal(mean=6.0, sigma=1.5)
        dst_bytes     = RNG.lognormal(mean=5.5, sigma=1.4)
        num_packets   = int(RNG.lognormal(mean=3.0, sigma=0.8))
        protocol      = RNG.choice([0, 1, 2], p=[0.6, 0.3, 0.1])   # TCP, UDP, ICMP
        flag          = RNG.choice([0, 1, 2, 3], p=[0.7, 0.1, 0.1, 0.1])
        land          = 0
        wrong_frag    = int(RNG.poisson(0.01))
        urgent        = int(RNG.poisson(0.001))
        hot           = int(RNG.poisson(0.5))
        num_failed    = int(RNG.poisson(0.1))
        logged_in     = int(RNG.random() > 0.3)
        num_file_ops  = int(RNG.poisson(0.2) * logged_in)
        num_shells    = int(RNG.poisson(0.01) * logged_in)
        num_access    = int(RNG.poisson(0.1) * logged_in)
        count         = int(RNG.lognormal(mean=2.5, sigma=0.7))
        srv_count     = int(RNG.lognormal(mean=2.0, sigma=0.8))
        serror_rate   = RNG.beta(1, 20)
        rerror_rate   = RNG.beta(1, 30)
        same_srv_rate = RNG.beta(8, 2)
        diff_srv_rate = RNG.beta(1, 8)
        dst_host_count= int(RNG.lognormal(mean=4.0, sigma=0.6))
        hour_of_day   = int(RNG.choice(range(24), p=_business_hour_dist()))

        records.append({
            "duration": duration,
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "num_packets": num_packets,
            "protocol": protocol,
            "flag": flag,
            "land": land,
            "wrong_frag": wrong_frag,
            "urgent": urgent,
            "hot": hot,
            "num_failed_logins": num_failed,
            "logged_in": logged_in,
            "num_file_operations": num_file_ops,
            "num_shells": num_shells,
            "num_access_files": num_access,
            "count": count,
            "srv_count": srv_count,
            "serror_rate": serror_rate,
            "rerror_rate": rerror_rate,
            "same_srv_rate": same_srv_rate,
            "diff_srv_rate": diff_srv_rate,
            "dst_host_count": dst_host_count,
            "hour_of_day": hour_of_day,
        })
    return pd.DataFrame(records)


def _business_hour_dist():
    """Weight hours 8–18 more heavily."""
    weights = np.ones(24) * 0.02
    weights[8:18] = 0.06
    return weights / weights.sum()


# ---------------------------------------------------------------------------
# Anomaly generators (one per attack class)
# ---------------------------------------------------------------------------

def generate_port_scan(n: int = 100) -> pd.DataFrame:
    """High connection count, low bytes, many different services."""
    df = generate_normal(n)
    df["count"]         = RNG.integers(200, 511, n)
    df["srv_count"]     = RNG.integers(1, 10, n)
    df["src_bytes"]     = RNG.uniform(0, 100, n)
    df["dst_bytes"]     = RNG.uniform(0, 50, n)
    df["duration"]      = RNG.uniform(0, 0.5, n)
    df["diff_srv_rate"] = RNG.uniform(0.8, 1.0, n)
    df["serror_rate"]   = RNG.uniform(0.5, 1.0, n)
    df["label"]         = "port_scan"
    return df


def generate_dos(n: int = 100) -> pd.DataFrame:
    """High packet rate, short duration, many connections to same service."""
    df = generate_normal(n)
    df["num_packets"]   = RNG.integers(500, 5000, n)
    df["duration"]      = RNG.uniform(0, 0.1, n)
    df["src_bytes"]     = RNG.uniform(5000, 50000, n)
    df["count"]         = RNG.integers(400, 511, n)
    df["same_srv_rate"] = RNG.uniform(0.9, 1.0, n)
    df["serror_rate"]   = RNG.uniform(0.7, 1.0, n)
    df["label"]         = "dos"
    return df


def generate_exfiltration(n: int = 100) -> pd.DataFrame:
    """High dst_bytes, unusual hours, long duration."""
    df = generate_normal(n)
    df["dst_bytes"]     = RNG.lognormal(mean=12.0, sigma=0.8, size=n)
    df["src_bytes"]     = RNG.lognormal(mean=5.0, sigma=0.5, size=n)
    df["duration"]      = RNG.uniform(100, 3600, n)
    df["hour_of_day"]   = RNG.choice([0, 1, 2, 3, 22, 23], n)
    df["logged_in"]     = 1
    df["num_file_operations"] = RNG.integers(50, 500, n)
    df["label"]         = "exfiltration"
    return df


def generate_brute_force(n: int = 100) -> pd.DataFrame:
    """Repeated failed logins, high connection count to same service."""
    df = generate_normal(n)
    df["num_failed_logins"] = RNG.integers(3, 20, n)
    df["logged_in"]     = 0
    df["count"]         = RNG.integers(100, 300, n)
    df["same_srv_rate"] = RNG.uniform(0.8, 1.0, n)
    df["rerror_rate"]   = RNG.uniform(0.5, 1.0, n)
    df["label"]         = "brute_force"
    return df


# ---------------------------------------------------------------------------
# Adversarial perturbation functions
# ---------------------------------------------------------------------------

def perturb_gaussian(X: np.ndarray, epsilon: float) -> np.ndarray:
    """Add Gaussian noise proportional to feature std."""
    noise = RNG.normal(0, epsilon, X.shape)
    return X + noise * X.std(axis=0)


def perturb_feature_mask(X: np.ndarray, mask_fraction: float) -> np.ndarray:
    """Zero out a fraction of features per sample."""
    X_p = X.copy()
    n_features = X.shape[1]
    n_mask = max(1, int(mask_fraction * n_features))
    for i in range(X.shape[0]):
        cols = RNG.choice(n_features, n_mask, replace=False)
        X_p[i, cols] = 0.0
    return X_p


def perturb_mimicry(X_anomaly: np.ndarray, X_normal: np.ndarray,
                    alpha: float) -> np.ndarray:
    """
    Mimicry attack: shift anomaly samples toward normal centroid.
    alpha=0 → no shift; alpha=1 → fully at normal centroid.
    """
    normal_centroid = X_normal.mean(axis=0)
    return X_anomaly + alpha * (normal_centroid - X_anomaly)


def perturb_low_and_slow(X: np.ndarray, intensity: float) -> np.ndarray:
    """
    Low-and-slow: reduce the anomaly signal by scaling extremes toward mean.
    intensity=0 → no change; intensity=1 → fully mean-reverted.
    """
    col_means = X.mean(axis=0)
    return X + intensity * (col_means - X)


# ---------------------------------------------------------------------------
# Full dataset builder
# ---------------------------------------------------------------------------

def build_dataset(
    n_normal_train: int = 800,
    n_normal_test:  int = 200,
    n_anomaly_each: int = 75,
    output_dir: str = "data"
) -> dict:
    Path(output_dir).mkdir(exist_ok=True)

    # Generate normal traffic
    normal_all  = generate_normal(n_normal_train + n_normal_test)
    normal_train = normal_all.iloc[:n_normal_train].copy()
    normal_test  = normal_all.iloc[n_normal_train:].copy()
    normal_train["label"] = "normal"
    normal_test["label"]  = "normal"

    # Generate anomalies
    anomalies = pd.concat([
        generate_port_scan(n_anomaly_each),
        generate_dos(n_anomaly_each),
        generate_exfiltration(n_anomaly_each),
        generate_brute_force(n_anomaly_each),
    ], ignore_index=True)

    # Test set: normal + all anomalies
    test_set = pd.concat([normal_test, anomalies], ignore_index=True).sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    # Binary labels for evaluation
    test_labels = (test_set["label"] != "normal").astype(int).values
    attack_labels = test_set["label"].values

    # Save
    normal_train.to_csv(f"{output_dir}/train_normal.csv", index=False)
    test_set.to_csv(f"{output_dir}/test_set.csv", index=False)

    meta = {
        "n_train_normal": len(normal_train),
        "n_test_normal": int((test_set["label"] == "normal").sum()),
        "n_test_anomaly": int((test_set["label"] != "normal").sum()),
        "anomaly_classes": ["port_scan", "dos", "exfiltration", "brute_force"],
        "n_features": len([c for c in normal_train.columns if c != "label"]),
    }
    with open(f"{output_dir}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[Dataset] Train: {meta['n_train_normal']} normal samples")
    print(f"[Dataset] Test:  {meta['n_test_normal']} normal + {meta['n_test_anomaly']} anomalies")
    print(f"[Dataset] Features: {meta['n_features']}")

    return {
        "train_normal": normal_train,
        "test_set": test_set,
        "test_labels": test_labels,
        "attack_labels": attack_labels,
        "meta": meta
    }


FEATURE_COLS = [
    "duration", "src_bytes", "dst_bytes", "num_packets", "protocol",
    "flag", "land", "wrong_frag", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_file_operations", "num_shells", "num_access_files",
    "count", "srv_count", "serror_rate", "rerror_rate", "same_srv_rate",
    "diff_srv_rate", "dst_host_count", "hour_of_day"
]
