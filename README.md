# Adversarial Robustness Benchmark: Isolation Forest vs. One-Class SVM vs. Autoencoder

> A comparative study of three unsupervised anomaly detectors under four adversarial perturbation regimes on synthetic network traffic data.

**Author:** Judah Idowu · [judahidowu.lovable.app](https://judahidowu.lovable.app) · [LinkedIn](https://linkedin.com/in/judah-idowu)  
**Related work:** [IoT Anomaly Detection (2025)](https://doi.org/10.13140/RG.2.2.23518.14408) · [LLM Injection Detector](https://github.com/judahidowu/llm-injection-detector)

---

## Overview

Most benchmarks for unsupervised anomaly detection evaluate performance on clean held-out data. This project asks a different question: **how does detection performance degrade as an adversary systematically perturbs attack samples to evade detection?**

We compare three standard unsupervised detectors:

| Detector | Approach | Key parameter |
|---|---|---|
| **Isolation Forest (IF)** | Random tree ensemble; anomalies isolated via short path lengths | `n_estimators=200`, `contamination=0.05` |
| **One-Class SVM (OC-SVM)** | RBF kernel boundary around normal data in feature space | `nu=0.05`, `gamma=scale` |
| **Autoencoder (AE)** | Neural reconstruction error as anomaly signal | `16→8→4→8→16`, `epochs=80` |

All three are trained exclusively on normal (benign) data and evaluated against four classes of synthetic network attack traffic, under four adversarial perturbation types.

This extends the methodology from [Idowu (2025)](https://doi.org/10.13140/RG.2.2.23518.14408) and the "Security Decay" framing developed in my UEBA robustness manuscript (in preparation).

---

## Results

### Baseline Performance (Clean Test Data)

| Detector | AUC-ROC | Avg Precision | F1 (Anomaly) | Recall | Precision | Accuracy |
|---|---|---|---|---|---|---|
| **One-Class SVM** | **1.0000** | **1.0000** | **0.9983** | **1.0000** | **0.9967** | **0.9980** |
| Isolation Forest | 0.9981 | 0.9987 | 0.9885 | 1.0000 | 0.9772 | 0.9860 |
| Autoencoder | 1.0000 | 1.0000 | 0.3651 | 0.2233 | 1.0000 | 0.5340 |

![Baseline Comparison](figures/baseline_comparison.png)

**Notable finding on the Autoencoder:** Despite achieving AUC-ROC = 1.0000, the Autoencoder's F1 score is only 0.3651. This is a threshold calibration problem — the reconstruction error distribution requires careful threshold tuning, which does not translate well from the validation set to test. AUC-ROC measures discriminability but not calibration; F1 measures practical detection utility. The discrepancy illustrates why reporting AUC alone is insufficient for evaluating anomaly detectors intended for operational deployment.

![Radar Comparison](figures/radar_comparison.png)

---

## Security Decay: Evasion Curves

We apply four adversarial perturbation types to the anomaly samples and measure how AUC-ROC degrades as perturbation strength increases.

![Evasion Curves](figures/evasion_curves.png)

### Perturbation types

| Type | Description | Key finding |
|---|---|---|
| **Gaussian noise** | Additive noise proportional to feature std | IF is *more* robust than OC-SVM under noise — OC-SVM collapses at ε≥0.25 |
| **Feature masking** | Zero-out a random fraction of features | IF degrades gracefully (AUC ~0.90 at 70% masking); OC-SVM remains robust; AE collapses |
| **Mimicry attack** | Shift anomaly samples toward normal centroid by α | OC-SVM catastrophically fails at α=0.9 (AUC→0.57); IF degrades more gradually |
| **Low-and-slow** | Scale extremes toward mean to reduce anomaly signal intensity | IF most robust; OC-SVM fails immediately for non-zero intensity |

### Key cross-detector findings

1. **OC-SVM is brittle under distribution shift.** It achieves the highest clean-data performance but collapses under mimicry attacks at α≥0.8 and under low-and-slow attacks at any non-zero intensity. Its tight decision boundary is its strength in clean conditions and its weakness under adaptive perturbation.

2. **Isolation Forest degrades more gracefully.** Its ensemble of random trees provides broader coverage of feature space, making it less sensitive to perturbations that shift samples near the normal boundary. This confirms findings from my prior IoT research and UEBA manuscript.

3. **The Autoencoder's threshold calibration problem persists across perturbations.** Its AUC remains high under all four perturbation types, but its operational F1 never recovers — threshold sensitivity is the fundamental limitation, not discriminability.

4. **Gaussian noise makes Isolation Forest *better*.** At ε=3.0, IF detection rate increases to 90%. Adding noise to attack samples makes them *more* anomalous from the forest's perspective — noise amplifies the statistical outlier signal. This is a counterintuitive result with implications for adversarial evasion strategy.

---

## Attack-Class Breakdown

Detection performance across four synthetic attack classes:

![Attack Breakdown](figures/attack_breakdown.png)

| Detector | Port Scan | DoS | Exfiltration | Brute Force |
|---|---|---|---|---|
| Isolation Forest | 0.955 | 0.955 | 0.955 | 0.955 |
| One-Class SVM | 0.993 | 0.993 | 0.993 | 0.993 |
| **Autoencoder** | **0.000** | **0.000** | **0.944** | **0.000** |

The Autoencoder detects exfiltration (F1=0.944) but completely fails on port scan, DoS, and brute force. This is explained by the attack structure: exfiltration produces unusually high byte counts and long durations — features the autoencoder must reconstruct accurately, producing large reconstruction errors. Port scan, DoS, and brute force exploit different features (connection counts, rates, failed logins) that the autoencoder's reconstruction learns to handle more generically.

---

## Training Size Sensitivity

How does performance scale with the number of normal training samples?

![Training Size](figures/training_size.png)

**Key finding:** Isolation Forest reaches near-ceiling performance (AUC≥0.99) with as few as 80 training samples. OC-SVM achieves AUC=1.0000 from n=40 onward. Both are extremely data-efficient — a practically important property for deployment in environments where labelled normal data is scarce.

The Autoencoder's F1 remains flat across all training sizes, confirming that its limitation is structural (threshold calibration) rather than data-related. More training data does not fix the problem.

---

## Dataset

Fully synthetic network traffic dataset with 23 features modelled on NSL-KDD / CICIDS2017 distributions:

| Split | Normal | Port Scan | DoS | Exfiltration | Brute Force |
|---|---|---|---|---|---|
| Train | 800 | — | — | — | — |
| Test | 200 | 75 | 75 | 75 | 75 |

All detectors are trained on normal traffic only. No anomaly labels are seen during training. The test set contains 500 samples total (200 normal, 300 across 4 attack classes).

---

## Project Structure

```
anomaly-detector-benchmark/
├── src/
│   ├── data_gen.py      # Synthetic dataset + adversarial perturbation functions
│   ├── detectors.py     # IF, OC-SVM, Autoencoder (pure NumPy AE — no torch/tf)
│   ├── experiment.py    # 4 experiments → /results
│   └── figures.py       # 5 figures → /figures
├── notebooks/
│   └── analysis.ipynb   # Full walkthrough
├── data/                # Generated CSVs + meta.json
├── results/             # Experiment outputs (JSON)
├── figures/             # All plots (PNG)
└── requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/judahidowu/anomaly-detector-benchmark
cd anomaly-detector-benchmark
pip install -r requirements.txt

python src/experiment.py   # runs all 4 experiments
python src/figures.py      # generates all figures
jupyter notebook notebooks/analysis.ipynb
```

### Train and evaluate a detector

```python
from src.data_gen import build_dataset, FEATURE_COLS, perturb_mimicry
from src.detectors import IsolationForestDetector

dataset = build_dataset()
X_train = dataset["train_normal"][FEATURE_COLS].values
X_test  = dataset["test_set"][FEATURE_COLS].values
y_test  = dataset["test_labels"]

det = IsolationForestDetector(n_estimators=200)
det.fit(X_train)
metrics = det.evaluate(X_test, y_test, threshold=0.3)
print(metrics)
```

### Run an evasion experiment

```python
from src.data_gen import perturb_mimicry
import numpy as np

normal_mask  = y_test == 0
anomaly_mask = y_test == 1

for alpha in [0.0, 0.3, 0.6, 0.9]:
    X_anom_p = perturb_mimicry(X_test[anomaly_mask], X_test[normal_mask], alpha)
    X_eval   = np.vstack([X_test[normal_mask], X_anom_p])
    y_eval   = np.concatenate([np.zeros(normal_mask.sum()), np.ones(anomaly_mask.sum())])
    m = det.evaluate(X_eval, y_eval, threshold=0.3)
    print(f"α={alpha:.1f}  AUC={m['auc_roc']:.4f}  F1={m['f1_anomaly']:.4f}")
```

---

## Implementation Notes

The **Autoencoder is implemented in pure NumPy** — no PyTorch or TensorFlow dependency. Architecture: `input → 16 → 8 → 4 → 8 → 16 → output` with sigmoid activations, Xavier initialisation, and mini-batch SGD with momentum. This makes the entire benchmark reproducible in any Python environment with only `numpy`, `scikit-learn`, and `matplotlib`.

---

## Limitations

1. **Synthetic data.** Real network traffic has temporal structure, protocol-level dependencies, and class imbalance ratios that synthetic generation cannot fully capture. Results on NSL-KDD and CICIDS2017 are reported in the companion manuscript.

2. **Threshold sensitivity.** The Autoencoder's operational performance is heavily threshold-dependent. A holdout validation set for threshold calibration would likely close much of the F1 gap — this is not tested here.

3. **No temporal modelling.** All three detectors treat each sample independently. Sequence-aware models (LSTM autoencoders, online Isolation Forest) would likely improve performance on low-and-slow attacks specifically.

4. **Adversarial awareness.** The perturbation functions model an adaptive adversary with knowledge of the feature space but not of the specific model boundary. White-box adversarial examples (gradient-based for the AE, analytical for OC-SVM) would represent a stronger threat model.

---

## Related Work

- **Liu, F. T., Ting, K. M., & Zhou, Z. H.** (2008). Isolation forest. *ICDM 2008.*
- **Schölkopf, B., et al.** (2001). Estimating the support of a high-dimensional distribution. *Neural Computation.*
- **Sakurada, M., & Yairi, T.** (2014). Anomaly detection using autoencoders with nonlinear dimensionality reduction. *MLSDA Workshop.*
- **Idowu, J.** (2025). Deploying Isolation Forest at the Edge. *IRE Journals, 8(7).* [doi:10.13140/RG.2.2.23518.14408](https://doi.org/10.13140/RG.2.2.23518.14408)
- **Idowu, J.** (manuscript in preparation). Evaluating the Robustness of Isolation Forest in UEBA: A Case Study on the NSL-KDD Dataset.

---

## License

MIT
