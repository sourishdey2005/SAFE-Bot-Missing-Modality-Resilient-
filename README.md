# SAFE-Bot: Missing-Modality Resilient and Conformal-Calibrated Multimodal Healthcare Assistant Framework

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org/)
[![Hardware](https://img.shields.io/badge/Compute-Dual%20NVIDIA%20T4%20(32GB)-76B900.svg?style=flat&logo=nvidia)](https://www.nvidia.com/)
[![Evaluation](https://img.shields.io/badge/Validation-Zero--Leakage%20Subject--Disjoint-00599C.svg?style=flat)](#experimental-results)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=flat)](LICENSE)

**SAFE-Bot** is an end-to-end multimodal physiological triage and explainable decision-support framework engineered for autonomous healthcare assistant robots. Built to address real-world clinical robotics deployment challenges—asynchronous sensor disconnection, overconfident neural predictions, and opaque black-box alerts—SAFE-Bot combines **Modality-Dropout Cross-Modal Distillation (MD-CMKD)**, **Distribution-Free Split Conformal Prediction**, and **Perturbation-Faithful Integrated Gradients** within a compact **4.70 ms** edge-inference footprint.

---



<img width="4761" height="2811" alt="fig2_safebot_journal_results" src="https://github.com/user-attachments/assets/c3053bce-02f2-4041-9eee-9f93221d6c03" />
<img width="3900" height="2061" alt="fig1_multimodal_signal_cohort" src="https://github.com/user-attachments/assets/3617310a-558d-4c29-82d0-625a9abbd045" />
<img width="3861" height="2661" alt="fig4_bidmc_clinical_validation" src="https://github.com/user-attachments/assets/ef345d54-3533-4f59-b165-0bb0d417393f" />
<img width="3280" height="2221" alt="Fig_A09_XAI_Saliency_Faithfulness" src="https://github.com/user-attachments/assets/82af7d51-06b1-497f-ad0a-1c739fccb3ce" />
<img width="3274" height="2221" alt="Fig_A08_Latent_Manifold_Alignment" src="https://github.com/user-attachments/assets/eac2cd6e-f6ff-464b-9944-99013ed977e1" />
<img width="3265" height="2221" alt="Fig_A06_MDCMKD_Ablation_Retention" src="https://github.com/user-attachments/assets/3dbd51d7-0709-4c71-a745-0dc5dd24d2d2" />
<img width="3284" height="2221" alt="Fig_A02_Biomarker_Distributions" src="https://github.com/user-attachments/assets/bdb5bba3-d5e3-4c04-bd66-13cd969f9b35" />
<img width="3273" height="2221" alt="Fig_A01_Waveform_Spectral_Analysis" src="https://github.com/user-attachments/assets/8b5c4f04-9e7c-426f-817f-4892a497c9ff" />



## Table of Contents
1. [Core Contributions](#core-contributions)
2. [System Architecture](#system-architecture)
3. [Repository Structure](#repository-structure)
4. [Datasets & Zero-Leakage Protocol](#datasets--zero-leakage-protocol)
5. [Experimental Results](#experimental-results)
   - [Cohort I: WESAD Ambulatory Affect & Stress Benchmark](#cohort-i-wesad-ambulatory-affect--stress-benchmark)
   - [Cohort II: BIDMC Clinical ICU Generalization](#cohort-ii-bidmc-clinical-icu-generalization)
   - [Split Conformal Calibration & Robotic Triage Policy](#split-conformal-calibration--robotic-triage-policy)
   - [Quantitative Explainability & Edge Latency](#quantitative-explainability--edge-latency)
6. [Installation & Reproduction](#installation--reproduction)
7. [Dataset Acknowledgments](#dataset-acknowledgments)

---

## Core Contributions

1. **Modality-Dropout Cross-Modal Distillation (MD-CMKD):**
   During training, stochastic hardware sensor failures are simulated by masking either the thoracic/chest stream ($p = 0.25$) or the peripheral wrist stream ($p = 0.25$). A joint cross-entropy and cosine latent-alignment objective forces degraded-sensor representations $\hat{z}$<sub>drop</sub> to align with full-telemetry representations $z$<sub>full</sub>:

  $$
L_{total} = 0.5 L_{CE}(y, \hat{y}_{full}) + 0.5 L_{CE}(y, \hat{y}_{drop}) + \lambda_{KD}\big(1 - \cos(\hat{z}_{drop}, \text{sg}(z_{full}))\big)
$$

   This yields **+9.44%** and **+10.04%** accuracy recovery on WESAD under wrist and chest disconnection, respectively.

2. **Split Conformal Uncertainty & Active Robotic Triage Policy:**
   Replaces uncalibrated softmax scores with distribution-free conformal prediction sets $\mathcal{C}(x)$ guaranteeing $P(Y_{\mathrm{test}} \in \mathcal{C}(X_{\mathrm{test}})) \ge 1 - \alpha$. When $\vert{}\mathcal{C}(x)\vert{} = 1$, the robot executes autonomous monitoring or intervention; when $\vert{}\mathcal{C}(x)\vert{} > 1$, the robot recognizes clinical ambiguity and triggers an active patient verification inquiry.

3. **Causal Explainability & Counterfactual Biomarker Guidance:**
   Combines multi-channel Integrated Gradients across raw physiological waveforms with standardized IQR biomarker deviation profiles, verified via perturbation-based Insertion and Deletion Area Under the Curve (AUC) faithfulness audits.

4. **Multi-Cohort Validation & Edge Efficiency:**
   Evaluated strictly using **subject-disjoint 5-fold cross-validation** (`GroupKFold`) across both ambulatory wearable subjects (**WESAD**, $N = 15$) and critically ill ICU patients (**BIDMC**, $N = 53$), achieving **4.70 ms** inference latency per 30-second multimodal window.

---

## System Architecture

```text
[Chest Node: ECG, EDA, EMG, RESP, TEMP, ACC] ──► Multi-Scale 1D-ResNet-SE ──┐
                                                                             ├──► Bidirectional Cross-Modal ──► MD-CMKD Latent ──► Split Conformal ──► Robotic Policy
[Wrist Node: BVP/PPG, EDA, TEMP, ACC]        ──► Multi-Scale 1D-ResNet-SE ──┤         Attention Fusion          Alignment Head      Calibrator (1-α)     (Auto / Inquiry)
                                                                             │
[28 Physiological & Spectral Biomarkers]     ──► Gated Residual Encoder   ──┘

```

* **Multi-Rate Synchronization:** Resamples heterogeneous sensor streams (700 Hz RespiBAN, 125 Hz bedside ICU monitors, 4–64 Hz Empatica E4) onto a unified **64 Hz** grid across 30-second sliding windows (`1920` samples) with per-subject robust IQR normalization.
* **Dual-GPU Training:** Distributed across dual NVIDIA T4 GPUs (`torch.nn.DataParallel`) using FP16 Automatic Mixed Precision (`torch.amp.autocast`) and Cosine Annealing learning rate scheduling.

---

## Repository Structure

```text
SAFE-Bot/
├── notebooks/
│   ├── 01_SAFEBot_WESAD_DualT4_Pipeline.ipynb      # Cohort I training, ablations, XAI & conformal analysis
│   ├── 02_SAFEBot_BIDMC_ICU_Validation.ipynb       # Cohort II clinical ICU generalization & sensor-drop audit
│   └── 03_SAFEBot_Extended_Visual_Analysis.ipynb   # 10 publication-grade 2x2 multi-panel figures (300 DPI)
├── results/
│   ├── table1_overall_benchmark.csv                # WESAD multi-regime benchmark summary
│   ├── table2_fold_breakdown.csv                   # Subject-disjoint 5-fold per-fold metrics
│   ├── table3_conformal_calibration.csv            # Split conformal coverage & robotic autonomy rates
│   ├── table4_ablation_comparison.csv              # Classical ML & MD-CMKD ablation study
│   ├── table5_robotic_triage_cases.csv             # Concrete clinical triage logs & counterfactual drivers
│   ├── table6_bidmc_clinical_benchmark.csv         # BIDMC ICU generalization & sensor-drop results
│   └── table7_bidmc_conformal_calibration.csv      # BIDMC conformal calibration guarantees
├── figures/
│   ├── fig1_multimodal_signal_cohort.png           # Synchronized waveforms & subject distribution
│   ├── fig2_safebot_journal_results.png            # 6-panel WESAD convergence, ROC, CM, dropout & XAI
│   ├── fig3_conformal_robot_policy.png             # Conformal coverage & active inquiry policy
│   ├── fig4_bidmc_clinical_validation.png          # 4-panel BIDMC ICU ROC, CM, dropout & coverage
│   ├── Fig_A01_Waveform_Spectral_Analysis.png      # Extended 2x2 analysis suite (A01–A10)
│   └── figure_captions.txt                         # Publication-ready captions for all figures
└── README.md

```

---

## Datasets & Zero-Leakage Protocol

To prevent data leakage caused by overlapping windows from the same individual appearing in both training and validation sets, all preprocessing scalers (`RobustScaler`) and model parameters are evaluated using **strict subject-disjoint `GroupKFold(n_splits=5)**`:

1. **WESAD (Wearable Stress and Affect Detection):**
* **Cohort:** 15 subjects (2,151 synchronized 30-second windows, 50% overlap, $\ge 80\%$ label purity).
* **Modalities:** 8-channel chest RespiBAN + 6-channel wrist Empatica E4 + 28 domain biomarkers.
* **Classes:** `Baseline (Normal)`, `Acute Stress`, and `Amusement`.


2. **BIDMC PPG and Respiration Dataset (PhysioNet ICU Cohort):**
* **Cohort:** 53 critically ill adult ICU patients (2,438 synchronized 30-second windows, 10-second stride).
* **Modalities:** Lead-II chest ECG + thoracic impedance RESP + peripheral PPG + 18 morphology biomarkers (strictly excluding target bedside numerics `HR`, `RR`, and $\mathrm{SpO}_2$ from model inputs).
* **Classes:** `Stable Normal`, `Moderate Deviation`, and `Critical Distress`.



---

## Experimental Results

### Cohort I: WESAD Ambulatory Affect & Stress Benchmark

| Model / Operational Variant | Full Acc (%) | Full Macro-F1 | Full AUROC | No-Wrist Acc (%) | No-Chest Acc (%) |
| --- | --- | --- | --- | --- | --- |
| Random Forest (300 Trees, Biomarkers) | 87.54 | 0.8208 | 0.9604 | N/A | N/A |
| Extra Trees (300 Trees, Biomarkers) | 86.42 | 0.7571 | 0.9691 | N/A | N/A |
| Cross-Modal Fusion (Without MD-CMKD) | 87.96 | 0.8479 | 0.9405 | 81.40 | 69.50 |
| **SAFE-Bot (Proposed Full + MD-CMKD)** | **92.89** | **0.9070** | **0.9663** | **90.84** | **79.54** |

* **Per-Class Out-of-Fold F1-Scores (Full Telemetry):** Baseline = **0.9514**, Acute Stress = **0.9416**, Amusement = **0.8280**.
* **Benchmark Improvement:** Exceeds the original WESAD 3-class subject-independent benchmark (~80.0% accuracy) by **+12.89%**.

### Cohort II: BIDMC Clinical ICU Generalization

| Model / Operational Variant | Full Acc (%) | Full Macro-F1 | Full AUROC | No-PPG Acc (%) | No-ECG/RESP Acc (%) |
| --- | --- | --- | --- | --- | --- |
| Random Forest (300 Trees, Biomarkers) | 51.68 | 0.3696 | 0.6566 | N/A | N/A |
| Cross-Modal Fusion (Without MD-CMKD) | 66.45 | 0.6385 | 0.7813 | 53.94 | 61.24 |
| **SAFE-Bot (Proposed Full + MD-CMKD)** | **64.03** | **0.6002** | **0.7394** | **60.01** | **64.68** |

* Under peripheral pulse-oximeter dropout (`No-PPG`), **MD-CMKD** improves ICU patient-disjoint accuracy by **+6.07%** (`53.94%` $\rightarrow$ `60.01%`), and under thoracic lead dropout (`No-ECG/RESP`) by **+3.44%** (`61.24%` $\rightarrow$ `64.68%`).

### Split Conformal Calibration & Robotic Triage Policy

| Cohort | Miscoverage ($\alpha$) | Nominal Coverage (%) | Empirical Coverage (%) | Avg Set Size $\lvert\mathcal{C}(x)\rvert$ | Autonomous Singleton (%) | Active Robot Inquiry (%) |
| --- | --- | --- | --- | --- | --- | --- |
| **WESAD** | 0.01 | 99.0 | 99.44 | 2.608 | 5.86 | 94.14 |
| **WESAD** | **0.05** | **95.0** | **96.75** | **1.144** | **86.25** | **13.75** |
| **WESAD** | 0.10 | 90.0 | 93.68 | 1.000 | 100.00 | 0.00 |
| **BIDMC** | 0.01 | 99.0 | 99.26 | 2.934 | 0.66 | 99.34 |
| **BIDMC** | **0.05** | **95.0** | **94.50** | **2.783** | **1.56** | **98.44** |
| **BIDMC** | 0.20 | 80.0 | 79.82 | 1.626 | 57.75 | 42.25 |

### Quantitative Explainability & Edge Latency

* **On-Device Inference Latency:** **4.70 ms** per 30-second multimodal window (0.047% compute duty cycle at a 10-second sliding stride).
* **Causal Attribution Faithfulness:** Integrated Gradients top-$k$ temporal deletion produces a sharp monotonic confidence drop compared to random temporal masking, confirming that identified cardiac and electrodermal segments causally drive clinical predictions.

---

## Installation & Reproduction

### Prerequisites

* Python 3.10+
* PyTorch 2.0+ with CUDA support (tested on Dual NVIDIA T4 16 GB GPUs)
* Core libraries: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`

### Quick Start

```bash
git clone [https://github.com/sourishdey2005/SAFE-Bot.git](https://github.com/sourishdey2005/SAFE-Bot.git)
cd SAFE-Bot
pip install torch numpy pandas scipy scikit-learn matplotlib seaborn

```

1. **Cohort I (WESAD):** Attach the WESAD dataset (`S2`–`S17` `.pkl` archives) and execute `notebooks/01_SAFEBot_WESAD_DualT4_Pipeline.ipynb` to reproduce Tables 1–5 and Figures 1–3.
2. **Cohort II (BIDMC):** Attach the BIDMC CSV dataset (`bidmc_01`–`bidmc_53`) and execute `notebooks/02_SAFEBot_BIDMC_ICU_Validation.ipynb` to reproduce Tables 6–7 and Figure 4.
3. **Extended Multi-Panel Diagnostics:** Execute `notebooks/03_SAFEBot_Extended_Visual_Analysis.ipynb` to generate all 10 300-DPI $2 \times 2$ analytical figures (`Fig_A01`–`Fig_A10`).

---

## Dataset Acknowledgments

* **WESAD:** P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, and K. Van Laerhoven, *"Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection,"* in Proc. ACM ICMI, 2018, pp. 400–408.
* **BIDMC:** M. A. Pimentel et al., *"Toward a Robust Estimation of Respiratory Rate From Pulse Oximeters,"* IEEE Transactions on Biomedical Engineering, vol. 64, no. 8, pp. 1914–1923, 2017.

