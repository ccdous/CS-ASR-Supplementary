# Supplementary Analysis and Validation

**Layer-wise Soft Language-Group Routing with Gradient-Decoupled Recalibration for Improved Code-Switching ASR**

This page provides supplementary analysis and validation of the proposed recalibration mechanism.

**Test sets:** EN = LibriSpeech test-clean; ZH = ASRU-Man; CS = ASRU-CS.

### Key Findings

- **Recalibration remains effective with two-layer MLP routers**, achieving relative error reductions of 2.97%, 11.19%, and 3.15% on EN, ZH, and CS, respectively.
- **Gradient decoupling provides additional gains on all three test sets**, mainly through fewer substitution errors.

### Contents

1. [Recalibration with Two-Layer MLP Routers](#1-recalibration-with-two-layer-mlp-routers)
2. [Analysis of Gradient-Decoupled Recalibration](#2-analysis-of-gradient-decoupled-recalibration)

---

## 1. Recalibration with Two-Layer MLP Routers

### 1.1 Experimental Setup

To investigate whether the effectiveness of recalibration depends on the router architecture, we replace the linear language-group routers with two-layer MLPs. We evaluate the MLP routers with and without gradient-decoupled recalibration.

<p align="center">
  <img src="./router_architecture.png" width="500" alt="Comparison of router architectures">
</p>

<p align="center">
  <em>Figure 1. Comparison of language-group router architectures.</em>
</p>

Each of the six Group-MoE layers has an independent router. The remaining model architecture and training hyperparameters are kept unchanged. Both MLP variants are trained from scratch with the same random seed. The MLP routers introduce approximately 0.395M additional parameters compared with the linear routers.

### 1.2 Experimental Results

The linear-router results are taken from Table 2 of the paper, while the MLP-router results are from our supplementary experiments.

**Recognition error rates (%):**

| Group Router | Gradient-Decoupled Recalibration | EN WER ↓ | ZH CER ↓ | CS MER ↓ |
|:---|:---:|---:|---:|---:|
| Linear | ✗ | 4.61 | 2.70 | 9.09 |
| Linear | ✓ | **4.43** | **2.36** | **8.83** |
| Two-layer MLP | ✗ | 4.71 | 2.77 | 9.22 |
| Two-layer MLP | ✓ | **4.57** | **2.46** | **8.93** |

**Relative error reductions from recalibration:**

| Group Router | EN WER | ZH CER | CS MER |
|:---|---:|---:|---:|
| Linear | 3.90% | 12.59% | 2.86% |
| Two-layer MLP | **2.97%** | **11.19%** | **3.15%** |

*Note: Relative error reductions are calculated from the reported error rates.*

Recalibration consistently reduces recognition errors across all three test sets with both router architectures.

### 1.3 Findings

A more expressive router and gradient-decoupled recalibration address different aspects of language-group routing. Our recalibration refines the forward fusion weights while preserving the local gradient paths of the base mixture (Eqs. (8)–(9)).

With two-layer MLP routers, recalibration achieves relative error reductions of 2.97%, 11.19%, and 3.15% on EN, ZH, and CS, respectively. These gains are comparable to those obtained with linear routers.

**These results show that the benefits of recalibration are not limited to linear routers and remain evident with two-layer MLP routers.**

---

## 2. Analysis of Gradient-Decoupled Recalibration

### 2.1 Experimental Setup

To better understand the benefits of gradient decoupling and the different gains across test sets, we further analyze the recognition errors of two variants in Table 2 of the paper.

| Method | EN WER (%) ↓ | ZH CER (%) ↓ | CS MER (%) ↓ |
|:---|---:|---:|---:|
| Coupled Recalibration | 4.51 | 2.56 | 8.88 |
| Gradient-Decoupled Recalibration | **4.43** | **2.36** | **8.83** |

This analysis is based on existing decoding results, without additional training or changes to the model architecture.

### 2.2 Error Type Analysis

We analyze substitution (S), deletion (D), and insertion (I) errors across the three test sets.

**Error counts:**

| Dataset | Method | S | D | I | Total |
|:---|:---|---:|---:|---:|---:|
| EN | Coupled | 1946 | 184 | 241 | 2371 |
| EN | Grad.-Dec. | 1899 | 181 | 248 | 2328 |
| ZH | Coupled | 2914 | 409 | 215 | 3538 |
| ZH | Grad.-Dec. | 2660 | 392 | 212 | 3264 |
| CS | Coupled | 16465 | 906 | 724 | 18095 |
| CS | Grad.-Dec. | 16370 | 891 | 734 | 17995 |

**Changes in error counts (Grad.-Dec. − Coupled):**

| Dataset | ΔS | ΔD | ΔI | ΔTotal |
|:---|---:|---:|---:|---:|
| EN | **-47** | -3 | +7 | **-43** |
| ZH | **-254** | -17 | -3 | **-274** |
| CS | **-95** | -15 | +10 | **-100** |

The improvements across all three test sets mainly come from fewer substitution errors. On ASRU-Man, all three error types are reduced. On ASRU-CS, the increase in insertion errors partially offsets the reductions in substitution and deletion errors.

### 2.3 Language-wise Error Analysis

To further understand the relatively small MER reduction on ASRU-CS, we analyze Mandarin and English recognition errors separately.

**Language-wise error counts and error rates:**

| Language | Method | S | D | I | Total | Error Rate (%) |
|:---|:---|---:|---:|---:|---:|---:|
| Mandarin | Coupled | 11447 | 476 | 346 | 12269 | 6.75 |
| Mandarin | Grad.-Dec. | 11330 | 452 | 339 | 12121 | 6.67 |
| English | Coupled | 5018 | 429 | 378 | 5825 | 26.32 |
| English | Grad.-Dec. | 5040 | 438 | 395 | 5873 | 26.54 |

**Changes in error counts (Grad.-Dec. − Coupled):**

| Language | ΔS | ΔD | ΔI | ΔTotal |
|:---|---:|---:|---:|---:|
| Mandarin | -117 | -24 | -7 | **-148** |
| English | +22 | +9 | +17 | **+48** |
| Overall | -95 | -15 | +10 | **-100** |

*Note: The Other category contains one error in both variants and remains unchanged.*

Gradient decoupling reduces Mandarin errors by 148, while English errors increase by 48 in the code-switching test set. This partial offset helps explain the relatively small overall MER reduction on ASRU-CS.

### 2.4 Findings

Gradient-decoupled recalibration refines the forward fusion weights while preserving the local gradient paths of the base mixture (Eqs. (8)–(9)).

**Gradient decoupling provides additional recognition gains across all three test sets, mainly through fewer substitution errors.**

On ASRU-CS, gradient decoupling reduces the total number of errors by 100. Mandarin errors decrease by 148, while English errors increase by 48. This difference helps explain the relatively small overall MER reduction on ASRU-CS.

The underlying optimization factors behind these differences require further investigation.
