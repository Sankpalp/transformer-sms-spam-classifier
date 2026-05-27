# Transformer Encoder for SMS Spam Detection

> **IIT Bombay | Post Graduate Diploma in AI & Data Science**
> Assignment 2 · NLP & Transformer Architecture Module

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.83%25-brightgreen)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20SMS%20Spam-orange)

---

## Overview

A **Transformer Encoder Classifier built entirely from scratch in PyTorch** for binary SMS classification (Ham vs Spam) on the UCI SMS Spam Collection dataset.

| Metric | Value |
|---|:---:|
| **Test Accuracy** | **98.83%** |
| **Best Val Accuracy** | **98.92%** |
| HAM F1-score | 99.33% |
| SPAM F1-score | 95.50% |
| False Positives (ham flagged as spam) | **2 / 966** |
| Missed Spam | **11 / 149** |
| Model Parameters | **1,626,306** |
| Hardware | NVIDIA RTX 5050 (Blackwell, 8.55 GB VRAM) |

---

## Architecture

The model implements the full Transformer Encoder stack from first principles — no HuggingFace model weights, no pre-trained components.

```
Token IDs  (B, S=33)
     │
  Embedding × √d_model        [Vocab=8000 → d_model=128]
     │
  Positional Encoding          [Sinusoidal, fixed]
     │
  ┌──────────────────────────────────────┐
  │  Transformer Encoder Block × 3       │
  │  ┌──────────────────────────────┐    │
  │  │  Multi-Head Self-Attention   │    │
  │  │  (H=8 heads, d_k=16)        │    │
  │  └──────────────────────────────┘    │
  │  Add & LayerNorm                     │
  │  ┌──────────────────────────────┐    │
  │  │  Feed-Forward Network        │    │
  │  │  (d_ff=256, GELU)            │    │
  │  └──────────────────────────────┘    │
  │  Add & LayerNorm                     │
  └──────────────────────────────────────┘
     │
  Mean Pooling over sequence
     │
  Dropout (p=0.1)
     │
  Linear → 2 classes (Ham / Spam)
```

### Hyperparameters

| Parameter | Value | Rationale |
|---|:---:|---|
| Vocabulary Size | 8,000 | Covers ~99% of SMS word types |
| Max Sequence Length | 33 | 95th percentile of SMS token length |
| Embedding Dim (`d_model`) | 128 | Balanced capacity for short SMS |
| Attention Heads | 8 | Each head specialises on different sub-spaces |
| Encoder Layers | 3 | Sufficient depth for binary classification |
| Feed-Forward Dim | 256 | 2× d_model (standard ratio) |
| Dropout | 0.1 | Light regularisation |
| Precision | FP16 (AMP) | Mixed precision for RTX 5050 efficiency |

---

## Dataset

**UCI SMS Spam Collection** — 5,574 labelled SMS messages

| Split | Size | Ham | Spam |
|---|:---:|:---:|:---:|
| Train (70%) | 3,901 | 3,379 (86.6%) | 522 (13.4%) |
| Validation (10%) | 558 | 483 | 75 |
| Test (20%) | 1,115 | 966 | 149 |

**Class imbalance handling**: Inverse-frequency weighted cross-entropy loss (Ham weight: 0.577, Spam weight: 3.729 — spam penalised ~6.5× harder per miss).

---

## Training

```
Epoch |  Tr Loss |  Tr Acc |  Va Loss |  Va Acc
──────────────────────────────────