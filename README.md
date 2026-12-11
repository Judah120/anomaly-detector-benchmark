# Adversarial Robustness Benchmark: Isolation Forest vs. One-Class SVM vs. Autoencoder

> A comparative study of three unsupervised anomaly detectors on synthetic network traffic, under four perturbation regimes, with thresholds set on held-out normal data.

**Author:** Judah Idowu · [LinkedIn](https://linkedin.com/in/judah-idowu)  
**Related work:** [IoT Anomaly Detection (2025)](https://doi.org/10.13140/RG.2.2.23518.14408) · [LLM Injection Detector](https://github.com/Judah120/llm-injection-detector)

---

## Overview

Most benchmarks for unsupervised anomaly detection evaluate performance on clean held-out data. This project also asks: **how does detection change when attack samples are perturbed to look more like normal traffic?**

Three standard unsupervised detectors are compared:

| Detector | Approach | Key parameters |
|---|---|---|
| **Isolation Forest (IF)** | Random tree ensemble; anomalies are isolated with short path lengths | `n_estimators=200`, `contamination=0.05` |
| **One-Class SVM (OC-SVM)** | RBF kernel boundary around normal data | `nu=0.05`, `gamma=scale` |
| **Autoencoder (AE)** | Reconstruction error as the anomaly signal | `16→8→4→8→16`, `epochs=80` |

All three are trained only on normal traffic and evaluated against four classes of synthetic attack traffic.

---

## Evaluation protocol

1. The 800 normal training samples are split into a **fit set (640)** and a **validation set (160)** with a fixed seed.
2. Each detector is fit on the fit set only.
3. Each detector's decision threshold is set on the validation set so that about **5% of normal validation traffic is flagged** (target false positive rate 0.05). No test labels are used to choose thresholds.
4. That fixed threshold is used for every test, attack-class and evasion metric.
5. Scores are rescaled with the minimum and maximum score seen on the **training** data, stored at fit time. A sample's score depends only on that sample, not on what else is scored in the same call.

AUC-ROC and average precision are threshold free. Precision, recall, F1 and detection rate depend on the threshold above.

---

## Results

### Baseline performance (clean test data)

Test set: 200 normal and 300 attack samples.

| Detector | AUC-ROC | Avg Precision | F1 (attack) | Recall | Precision | Accuracy |
|---|---|---|---|---|---|---|
| Isolation Forest | 0.9978 | 0.9984 | 0.9631 | 1.0000 | 0.9288 | 0.9540 |
| One-Class SVM | 1.0000 | 1.0000 | 0.9677 | 1.0000 | 0.9375 | 0.9600 |
| Autoencoder | 1.0000 | 1.0000 | 0.9600 | 1.0000 | 0.9231 | 0.9500 |

![Baseline Comparison](figures/baseline_comparison.png)

**What this shows:**

- All three detectors catch every attack sample on clean data. The synthetic attack classes are very easy to separate from normal traffic, so clean-data results do not distinguish the detectors much.
- The false positive rate on test normals is higher than the 5% target set on validation data: about 11.5% for IF (23 of 200), 10% for OC-SVM (20 of 200) and 12.5% for AE (25 of 200). Thresholds tuned on a small validation set do not transfer exactly, which is worth knowing before deploying any of these detectors.

![Radar Comparison](figures/radar_comparison.png)

---

## Evasion curves

Four perturbation types are applied to the attack samples only. Detectors are not retrained and thresholds stay fixed.

![Evasion Curves](figures/evasion_curves.png)

| Perturbation | What it does | Result |
|---|---|---|
| **Mimicry** | Moves each attack sample toward the normal centroid by a fraction α | The only perturbation that evades all three detectors. At α = 0.9, AUC-ROC is 0.8434 for IF, 0.6942 for AE and 0.5690 for OC-SVM. Detection at the fixed threshold falls to 50.7% (IF), 46.3% (AE) and 44.3% (OC-SVM). |
| **Feature masking** | Sets a random fraction of features to zero | IF degrades most. At 70% masking, detection is 67.7% for IF, 91.0% for AE and 93.7% for OC-SVM. |
| **Gaussian noise** | Adds noise scaled to each feature's standard deviation | No evasion. Every detector keeps 100% detection at every level, because noise makes attack samples more unusual, not less. |
| **Low-and-slow** | Shrinks each attack sample toward the mean of the attack samples | No evasion. Every detector keeps 100% detection. As implemented, this moves attacks toward other attacks, not toward normal traffic, so it does not model a low-and-slow attacker. See Limitations. |

### Key cross-detector findings

1. **Isolation Forest keeps the best ranking under strong mimicry.** Its AUC-ROC at α = 0.9 (0.8434) is well above OC-SVM (0.5690), which is close to random ranking. At the fixed operating threshold, however, all three detectors miss roughly half of the attacks at α = 0.9. Better ranking does not automatically mean better detection at a fixed alert threshold.
2. **One-Class SVM is the most sensitive to mimicry in ranking terms**, falling from 0.9353 at α = 0.8 to 0.5690 at α = 0.9.
3. **Isolation Forest is the most sensitive to missing features.** Its random splits rely on whichever features are chosen, so zeroed features weaken more of its trees.

---

## Attack-class breakdown

![Attack Breakdown](figures/attack_breakdown.png)

At the fixed thresholds, every detector catches 100% of every attack class (75 samples each). Per-class F1 differs between detectors only because of false positives on the 200 normal samples: 0.8671 for IF, 0.8824 for OC-SVM and 0.8571 for AE, the same across all four classes for each detector. On this synthetic data, the breakdown does not separate the attack classes.

---

## Training size sensitivity

How does performance change with the number of normal training samples? The validation set stays fixed at 160 samples.

![Training Size](figures/training_size.png)

| n_train | IF AUC | IF Recall | OC-SVM AUC | OC-SVM Recall | AE AUC | AE Recall |
|---|---|---|---|---|---|---|
| 32 | 0.9495 | 0.8067 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 64 | 0.9711 | 0.8900 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 128 | 0.9850 | 0.9900 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 192 | 0.9930 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 640 | 0.9978 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**Key finding:** OC-SVM and AE reach perfect ranking and full recall from 32 training samples. Isolation Forest needs more data, reaching full recall from about 192 samples. On this data, Isolation Forest is the least data efficient of the three.

---

## Dataset

Fully synthetic network traffic dataset with 23 features loosely modeled on NSL-KDD and CICIDS2017 feature types:

| Split | Normal | Port Scan | DoS | Exfiltration | Brute Force |
|---|---|---|---|---|---|
| Fit | 640 | 0 | 0 | 0 | 0 |
| Validation | 160 | 0 | 0 | 0 | 0 |
| Test | 200 | 75 | 75 | 75 | 75 |

No attack samples are seen during training or threshold selection.

---

## Project structure

```
anomaly-detector-benchmark/
├── src/
│   ├── data_gen.py      # Synthetic dataset and perturbation functions
│   ├── detectors.py     # IF, OC-SVM, Autoencoder (pure NumPy AE, no torch or tf)
│   ├── experiment.py    # 4 experiments, results written to /results
│   └── figures.py       # 5 figures written to /figures
├── notebooks/
│   └── analysis.ipynb   # Walkthrough
├── data/                # Generated CSVs and meta.json
├── results/             # Experiment outputs (JSON)
├── figures/             # Plots (PNG)
└── requirements.txt
```

---

## Quickstart

Run everything from the repository root.

```bash
git clone https://github.com/Judah120/anomaly-detector-benchmark
cd anomaly-detector-benchmark
pip install -r requirements.txt

python src/experiment.py   # runs all 4 experiments
python src/figures.py      # generates all figures
jupyter notebook notebooks/analysis.ipynb
```

### Train a detector and set its threshold

```python
import sys
sys.path.append("src")

import numpy as np
from data_gen import build_dataset, FEATURE_COLS
from detectors import IsolationForestDetector

dataset = build_dataset()
X_normal = dataset["train_normal"][FEATURE_COLS].values.astype(float)
X_test   = dataset["test_set"][FEATURE_COLS].values.astype(float)
y_test   = dataset["test_labels"]

# Hold out normal data for threshold selection
rng = np.random.default_rng(42)
idx = rng.permutation(len(X_normal))
X_val, X_fit = X_normal[idx[:160]], X_normal[idx[160:]]

det = IsolationForestDetector(n_estimators=200)
det.fit(X_fit)
threshold = det.threshold_for_fpr(X_val, target_fpr=0.05)

metrics = det.evaluate(X_test, y_test, threshold=threshold)
print(metrics)
```

### Run a mimicry experiment

```python
from data_gen import perturb_mimicry

normal_mask  = y_test == 0
anomaly_mask = y_test == 1

for alpha in [0.0, 0.3, 0.6, 0.9]:
    X_anom_p = perturb_mimicry(X_test[anomaly_mask], X_test[normal_mask], alpha)
    X_eval   = np.vstack([X_test[normal_mask], X_anom_p])
    y_eval   = np.concatenate([np.zeros(normal_mask.sum()), np.ones(anomaly_mask.sum())])
    m = det.evaluate(X_eval, y_eval, threshold=threshold)
    print(f"alpha={alpha:.1f}  AUC={m['auc_roc']:.4f}  recall={m['recall_anomaly']:.4f}")
```

---

## Implementation notes

The **Autoencoder is implemented in pure NumPy**, with no PyTorch or TensorFlow dependency. Architecture: `input → 16 → 8 → 4 → 8 → 16 → output` with sigmoid hidden activations, a linear output layer, Xavier initialization and mini-batch SGD with momentum. The benchmark runs in any Python environment with `numpy`, `pandas`, `scikit-learn` and `matplotlib`.

Every detector exposes `raw_score()` in model units and `score()`, which rescales raw scores with training statistics. Use `threshold_for_fpr()` on held-out normal data to choose a threshold.

---

## Limitations

1. **Synthetic data that is easy to separate.** All three detectors reach an AUC-ROC of 1.0 or close to it on clean data. Real traffic has temporal structure, protocol dependencies and much subtler attacks. Results on real datasets such as NSL-KDD or CICIDS2017 are not included.
2. **Low-and-slow perturbation.** The current function pulls attack samples toward the mean of the attack set, not toward normal traffic, so it does not test evasion. A better version would reduce only the rate and volume features toward normal levels.
3. **Gaussian noise is applied to attacks only.** Adding noise makes attacks more unusual, so this regime cannot show evasion by design.
4. **Small validation set.** Thresholds set on 160 normal samples gave test false positive rates of 10% to 12.5% against a 5% target.
5. **No temporal modeling.** All three detectors score each sample independently.
6. **Threat model.** The perturbations assume an attacker who knows the feature space but not the model. White-box attacks would be stronger.

---

## Changelog

**December 2026: evaluation fixes**

- Scores were previously min-max normalized within each batch, so a sample's score depended on the other samples in the same call. Scores now use training statistics stored at fit time.
- Thresholds were previously chosen to maximize F1 on the test set. They are now set on a held-out normal validation set at a 5% target false positive rate.
- The evasion "detection rate" previously scored perturbed attacks on their own with a fixed 0.5 cutoff on batch-normalized scores. It now uses each detector's fixed validation threshold.
- Earlier README findings that depended on these issues have been removed, including the Autoencoder "threshold calibration paradox", the Autoencoder failing on three attack classes, Gaussian noise improving Isolation Forest, and One-Class SVM collapsing under noise and low-and-slow perturbation.

---

## Related work

- **Liu, F. T., Ting, K. M., & Zhou, Z. H.** (2008). Isolation forest. *ICDM 2008.*
- **Schölkopf, B., et al.** (2001). Estimating the support of a high-dimensional distribution. *Neural Computation.*
- **Sakurada, M., & Yairi, T.** (2014). Anomaly detection using autoencoders with nonlinear dimensionality reduction. *MLSDA Workshop.*
- **Idowu, J.** (2025). Deploying Isolation Forest at the Edge. *IRE Journals, 8(7).* [doi:10.13140/RG.2.2.23518.14408](https://doi.org/10.13140/RG.2.2.23518.14408)
