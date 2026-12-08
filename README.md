# Supplementary Analysis and Validation

**Layer-wise Soft Language-Group Routing with Recalibration for Code-Switching Speech Recognition**

This page provides supplementary analysis and validation of the proposed recalibration mechanism.
- [Analysis of Gradient-Decoupled Recalibration](#1-analysis-of-gradient-decoupled-recalibration)
- [Recalibration with Two-Layer MLP Routers](#2-recalibration-with-two-layer-mlp-routers)
---
## 1. Analysis of Gradient-Decoupled Recalibration

### 1.1 Experimental Setup

To better understand the benefits of gradient decoupling and the different gains across test sets, we further analyze the recognition errors of two variants in Table 2 of the paper.

| Method | EN WER (%) ↓ | ZH CER (%) ↓ | CS MER (%) ↓ |
|:---|---:|---:|---:|
| Coupled Recalibration | 4.51 | 2.56 | 8.88 |
| Gradient-Decoupled Recalibration | **4.43** | **2.36** | **8.83** |

*EN: LibriSpeech test-clean; ZH: ASRU-Man; CS: ASRU-CS.*

This analysis is based on existing decoding results, without additional training or changes to the model architecture.

### 1.2 Error Type Analysis

We analyze substitution (S), deletion (D), and insertion (I) errors across the three test sets.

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
| EN | -47 | -3 | +7 | -43 |
| ZH | -254 | -17 | -3 | -274 |
| CS | -95 | -15 | +10 | -100 |

The improvements across all three test sets mainly come from fewer substitution errors. On ASRU-Man, all three error types are reduced. On ASRU-CS, the increase in insertion errors partially offsets the reductions in substitution and deletion errors.

### 1.3 Language-wise Error Analysis

To further understand the relatively small MER reduction on ASRU-CS, we analyze Mandarin and English recognition errors separately.

| Language | Method | S | D | I | Total | Error Rate (%) |
|:---|:---|---:|---:|---:|---:|---:|
| Mandarin | Coupled | 11447 | 476 | 346 | 12269 | 6.75 |
| Mandarin | Grad.-Dec. | 11330 | 452 | 339 | 12121 | 6.67 |
| English | Coupled | 5018 | 429 | 378 | 5825 | 26.32 |
| English | Grad.-Dec. | 5040 | 438 | 395 | 5873 | 26.54 |

| Language | ΔS | ΔD | ΔI | ΔTotal |
|:---|---:|---:|---:|---:|
| Mandarin | -117 | -24 | -7 | -148 |
| English | +22 | +9 | +17 | +48 |
| Overall | -95 | -15 | +10 | -100 |

*Note: The Other category contains one error in both variants and remains unchanged.*

Gradient decoupling reduces Mandarin errors by 148, while English errors increase by 48 in the code-switching test set. This partial offset helps explain the relatively small overall MER reduction on ASRU-CS.

### 1.4 Findings

Gradient-decoupled recalibration refines the forward fusion weights while preserving the local gradient paths of the base mixture (Eqs. (8)–(9)).

- Gradient decoupling provides additional recognition gains across all three test sets.
- The improvements mainly come from fewer substitution errors.
- On ASRU-CS, additional English errors partially offset the gains in Mandarin recognition.

These findings provide further empirical support for gradient decoupling and partially explain the different gains across test sets.

---

## 2. Recalibration with Two-Layer MLP Routers

### 2.1 Experimental Setup

To investigate whether the effectiveness of recalibration depends on the router architecture, we replace the linear language-group routers with two-layer MLPs.

The two router architectures are:

- **Linear:** 256 → Linear → 2
- **Two-layer MLP:** 256 → Linear(256) → ReLU → Linear(2)

Each of the six Group-MoE layers has an independent router. The remaining model architecture and training hyperparameters are kept unchanged. Both MLP variants are trained from scratch with the same random seed (777).

The MLP routers introduce approximately 0.395M additional parameters.

### 2.2 Experimental Results

**Recognition error rates (%):**

| Group Router | Recalibration | EN WER ↓ | ZH CER ↓ | CS MER ↓ |
|:---|:---:|---:|---:|---:|
| Linear | ✗ | 4.61 | 2.70 | 9.09 |
| Linear | ✓ | **4.43** | **2.36** | **8.83** |
| Two-layer MLP | ✗ | 4.71 | 2.77 | 9.22 |
| Two-layer MLP | ✓ | **4.57** | **2.46** | **8.93** |

**Relative error reductions from recalibration:**

| Group Router | EN WER | ZH CER | CS MER |
|:---|---:|---:|---:|
| Linear | 3.90% | 12.59% | 2.86% |
| Two-layer MLP | 2.97% | 11.19% | 3.15% |

*Note: The MLP results are preliminary. Relative error reductions are calculated from the reported error rates.*

Recalibration consistently reduces recognition errors across all three test sets with both router architectures.

### 2.3 Findings

A more expressive router and gradient-decoupled recalibration address different aspects of language-group routing. Our recalibration refines the forward fusion weights while preserving the local gradient paths of the base mixture (Eqs. (8)–(9)).These results suggest that the benefits of recalibration are not limited to linear routers and remain evident when using a more expressive router.

- Recalibration remains effective with two-layer MLP routers across all three test sets.
- The relative error reductions are comparable to those obtained with linear routers.
- On ASRU-CS, recalibration achieves a relative MER reduction of 3.15% with MLP routers, compared with 2.86% with linear routers.

These results suggest that the benefits of recalibration are not limited to linear routers or merely compensating for their limited expressive capacity.
