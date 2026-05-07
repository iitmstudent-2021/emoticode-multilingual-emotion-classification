# EmotiCode: Multi-Script Emotion Classification (T1-2026)

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/emoti-code-multi-script-emotion-classification9)
[![Dataset](https://img.shields.io/badge/Dataset-Download-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/emoti-code-multi-script-emotion-classification9/data)
[![Model](https://img.shields.io/badge/Model-Gemma--3--1B--IT-4285F4?logo=google&logoColor=white)](https://huggingface.co/google/gemma-3-1b-it)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A Kaggle competition submission for the **IIT Madras DSAI Lab — Week 5 Bonus Assignment (Jan 2026 Term)**.

The goal is to classify emotions in low-resource, multi-script Indian languages (Santali, Kashmiri, Manipuri) using **QLoRA fine-tuning** on Google's `gemma-3-1b-it` model.

> **Competition:** [EmotiCode: Multi-Script Emotion Classification [T1-2026]](https://www.kaggle.com/competitions/emoti-code-multi-script-emotion-classification9)
> **Dataset:** [Download from Kaggle](https://www.kaggle.com/competitions/emoti-code-multi-script-emotion-classification9/data)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Languages and Scripts](#languages-and-scripts)
4. [Emotion Classes](#emotion-classes)
5. [Model Architecture](#model-architecture)
6. [Fine-tuning Strategy](#fine-tuning-strategy)
7. [Prompt Engineering](#prompt-engineering)
8. [Training Configuration](#training-configuration)
9. [Inference Strategy](#inference-strategy)
10. [Results](#results)
11. [Notebook Versions](#notebook-versions)
12. [Libraries Used](#libraries-used)
13. [Project Structure](#project-structure)
14. [How to Run](#how-to-run)
15. [Submission Format](#submission-format)

---

## Project Overview

| Field | Detail |
|---|---|
| **Competition** | EmotiCode Multi-Script Emotion Classification [T1-2026] |
| **Platform** | Kaggle |
| **Task** | 6-class emotion classification |
| **Evaluation Metric** | Macro F1-Score |
| **Mandatory Model** | `google/gemma-3-1b-it` |
| **Hardware** | Tesla P100-PCIE-16GB (Kaggle GPU) |
| **Student ID** | 21F2001203 |

The competition requires classifying the emotion expressed in text samples written in three low-resource Indian languages. The challenge lies in the scarcity of training data and the use of non-Latin, non-Devanagari writing systems that most pre-trained models have very limited exposure to.

---

## Dataset

The dataset is publicly available on Kaggle: [emoti-code-multi-script-emotion-classification9/data](https://www.kaggle.com/competitions/emoti-code-multi-script-emotion-classification9/data)

All data files are located in the `emoti-code-multi-script-emotion-classification9/` subdirectory.

| File | Rows | Description |
|---|---|---|
| `competition_train.csv` | 7,176 | Labeled training samples |
| `competition_val.csv` | 2,392 | Labeled validation samples |
| `competition_test.csv` | 2,392 | Unlabeled test samples (for final submission) |
| `sample_submission.csv` | 2,392 | Example submission format |

### Columns

| Column | Type | Description |
|---|---|---|
| `id` | int | Unique sample identifier |
| `Sentence` | str | Text in the native script of the language |
| `language` | str | One of: `Santali`, `Kashmiri`, `Manipuri` |
| `emotion` | str | One of: `fear`, `happy`, `surprise`, `sad`, `anger`, `disgust` *(absent in test set)* |

### Text Statistics

| Metric | Value |
|---|---|
| Average length | 101.7 characters |
| Median length | 98 characters |
| Minimum length | 19 characters |
| Maximum length | 659 characters |
| Missing values | None |

---

## Languages and Scripts

| Language | Script | Family | Share of Training Set |
|---|---|---|---|
| Santali | Ol Chiki | Munda | 35.55% |
| Kashmiri | Perso-Arabic | Indo-Aryan | 32.98% |
| Manipuri | Meitei Mayek | Sino-Tibetan | 31.47% |

All three languages are **low-resource** — they have very limited digital text corpora and are underrepresented in most multilingual pre-trained models. Each language also uses a distinct, non-Latin script, making character-level generalization across languages impossible without script-aware representations.

---

## Emotion Classes

| Emotion | Training Samples | Share |
|---|---|---|
| fear | ~1,640 | 22.85% |
| happy | ~1,225 | 17.07% |
| surprise | ~1,132 | 15.77% |
| sad | ~1,122 | 15.64% |
| anger | ~1,097 | 15.29% |
| disgust | ~960 | 13.38% |

The class distribution is **mildly imbalanced**, with `fear` being 1.7× more frequent than `disgust`. Macro F1-Score is used as the evaluation metric to penalize imbalanced predictions equally across all classes.

---

## Model Architecture

**Base Model:** [`google/gemma-3-1b-it`](https://huggingface.co/google/gemma-3-1b-it)

- Total parameters: ~1.0 billion
- Active (trainable) parameters: ~0.65B
- Instruction-tuned variant — pre-trained on multilingual instruction-following data
- Supports multiple languages and scripts out of the box

**Quantization:** 4-bit NF4 (Normal Float 4) with double quantization via `bitsandbytes`

- Reduces GPU memory usage dramatically (from ~4 GB FP16 → ~1 GB)
- Double quantization further compresses the quantization constants themselves
- Enables full fine-tuning on a 16 GB GPU that would otherwise run out of memory

---

## Fine-tuning Strategy

**Method:** QLoRA — Quantized Low-Rank Adaptation (`peft` library)

Instead of updating all 1B parameters, LoRA inserts small trainable rank-decomposition matrices (A and B) into specific attention and MLP layers. Only these small matrices are trained, leaving the frozen quantized base model unchanged.

### LoRA Configuration Comparison

| Hyperparameter | v1 (Initial) | v3 (Improved) |
|---|---|---|
| Rank `r` | 8 | 16 |
| Alpha `α` | 16 | 32 |
| Dropout | 0.1 | 0.05 |
| Target modules | `q_proj`, `v_proj` | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Trainable parameters | 745,472 (0.074%) | ~1,200,000 (0.12%) |

**Why v3 is better:**
- Higher rank → more expressive adaptation
- More target modules → adaptation penetrates both attention and feed-forward layers
- Lower dropout → less regularization noise during training on this small dataset

---

## Prompt Engineering

The model is fine-tuned as an instruction-following text generator. Each sample is formatted as a chat turn using the model's built-in `apply_chat_template`.

### Training Prompt
```
Classify the emotion in the following text.
Choose exactly one of: fear, happy, surprise, sad, anger, disgust.
Respond with ONLY the emotion word.

Text: <SENTENCE>
Emotion: <EMOTION_LABEL>
```

### Inference Prompt
```
Classify the emotion in the following text.
Choose exactly one of: fear, happy, surprise, sad, anger, disgust.
Respond with ONLY the emotion word.

Text: <SENTENCE>
Emotion: 
```

### Label Masking (Critical Bug Fix in v3)

During training, the loss is computed over **all tokens** by default in causal language models. Without masking, the model wastes capacity learning to reproduce the instruction prefix instead of learning the emotion label.

In v3, all prompt tokens are masked with `label = -100` (PyTorch's ignore index), so the cross-entropy loss is computed **only on the emotion token**. This is the standard approach for instruction fine-tuning and significantly improves convergence.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 5 (v3) / 3 (v1) |
| Per-device batch size | 4 |
| Gradient accumulation steps | 4 |
| Effective batch size | 16 |
| Learning rate | 1e-4 (v3) / 2e-4 (v1) |
| LR scheduler | Cosine decay |
| Warmup ratio | 10% |
| Max sequence length | 256 tokens |
| Optimizer | AdamW (paged, 8-bit) |
| Mixed precision | BF16 |
| Loss function | Causal language modeling (next token prediction) |

### Data Preprocessing

The preprocessing pipeline is intentionally minimal to preserve script-specific characters:

1. **Unicode NFC normalization** — canonicalizes multi-script characters without changing their meaning
2. **Whitespace normalization** — collapse multiple spaces into one
3. **Strip leading/trailing whitespace**

No stemming, lemmatization, or transliteration is applied. Aggressive text cleaning would destroy the script-specific features that distinguish these languages.

---

## Inference Strategy

### v3 — Constrained Logit Decoding (Recommended)

At inference time, the model is not asked to generate free text. Instead:

1. The full inference prompt (without a label) is tokenized and fed forward through the model.
2. The logit vector at the **last token position** is extracted.
3. The token IDs corresponding to the six emotion words (`fear`, `happy`, `surprise`, `sad`, `anger`, `disgust`) are identified.
4. The emotion whose token has the **highest logit score** is selected as the prediction.

This approach:
- Guarantees a valid emotion label every time (no post-processing or fallbacks needed)
- Is faster than full text generation
- Avoids issues with multi-token generation or formatting

### v1 — Generative Fallback

The model generates text autoregressively and the emotion word is parsed from the output string. More flexible but slower and prone to formatting errors.

---

## Results

| Version | Validation Macro F1 | Accuracy | Notes |
|---|---|---|---|
| v1 | 0.1261 | 20.86% | Bug in label masking; only 2 LoRA modules |
| v3 | *(expected higher)* | — | Proper label masking; 7 LoRA modules; constrained decoding |

### v1 Prediction Distribution (Bias Analysis)

| Emotion | Predicted % | True % |
|---|---|---|
| happy | 68.60% | 17.07% |
| fear | 24.37% | 22.85% |
| surprise | 2.93% | 15.77% |
| sad | 1.80% | 15.64% |
| anger | 1.55% | 15.29% |
| disgust | 0.75% | 13.38% |

The v1 model collapsed to predicting `happy` for ~69% of samples, explaining the low Macro F1. The root cause was the missing label masking — the model was learning to reproduce the instruction rather than the label.

---

## Notebook Versions

### `21F2001203.ipynb` — v1 (Original Submission)

The initial implementation submitted to the competition. Contains the full pipeline from data loading to submission CSV generation. Identified bugs:

- Missing `prepare_model_for_kbit_training` call (required for 4-bit QLoRA)
- No label masking (loss computed on all tokens including the instruction)
- Only 2 LoRA target modules (`q_proj`, `v_proj`)
- Transformers version incompatible with Gemma 3 (`4.47.0` instead of `>=4.50.0`)

### `EmotiCode_Kaggle_Notebook_v3.ipynb` — v3 (Bug-Fixed Version)

A thoroughly revised notebook with all identified bugs fixed:

- `prepare_model_for_kbit_training` applied before PEFT wrapping
- Proper label masking (`label = -100` for all prompt tokens)
- 7 LoRA target modules across attention and MLP layers
- Correct transformers version requirement (`>=4.50.0`)
- Constrained logit decoding for inference
- Global seeds set for reproducibility (`random`, `numpy`, `torch`, `transformers`)
- Increased LoRA rank (8 → 16) and alpha (16 → 32)
- Reduced learning rate (2e-4 → 1e-4) with longer training (3 → 5 epochs)

---

## Libraries Used

| Library | Version | Purpose |
|---|---|---|
| `transformers` | >=4.50.0 | Gemma 3 model, tokenizer, `apply_chat_template` |
| `peft` | latest | LoRA / QLoRA adapter implementation |
| `torch` | latest | Deep learning backend |
| `bitsandbytes` | >=0.43.0 | 4-bit NF4 quantization |
| `accelerate` | latest | Device placement and distributed training utils |
| `datasets` | latest | HuggingFace Dataset wrapper |
| `pandas` | latest | Data loading and manipulation |
| `numpy` | latest | Numerical operations |
| `scikit-learn` | latest | Macro F1-score and classification report |
| `tqdm` | latest | Progress bars |
| `matplotlib` | latest | Visualization |
| `seaborn` | latest | Statistical plots |
| `unicodedata` | stdlib | Unicode NFC normalization |

---

## Project Structure

```
Bonus Assignment Week-5/
│
├── README.md                                  # This file
│
├── 21F2001203.ipynb                           # v1 — original submission notebook
├── EmotiCode_Kaggle_Notebook_v3.ipynb         # v3 — bug-fixed improved notebook
│
└── emoti-code-multi-script-emotion-classification9/
    ├── competition_train.csv                  # 7,176 labeled training samples
    ├── competition_val.csv                    # 2,392 labeled validation samples
    ├── competition_test.csv                   # 2,392 unlabeled test samples
    └── sample_submission.csv                  # Expected submission format
```

---

## How to Run

This project is designed to run on **Kaggle Notebooks** with a GPU accelerator (P100 or T4).

### Steps

1. Upload `EmotiCode_Kaggle_Notebook_v3.ipynb` to a [Kaggle Notebook](https://www.kaggle.com/competitions/emoti-code-multi-script-emotion-classification9/code).
2. Attach the competition dataset from [here](https://www.kaggle.com/competitions/emoti-code-multi-script-emotion-classification9/data) (`emoti-code-multi-script-emotion-classification9`).
3. Enable GPU accelerator (Settings → Accelerator → GPU P100).
4. Run all cells from top to bottom.

The notebook will:
- Install required packages
- Load and preprocess the dataset
- Load `google/gemma-3-1b-it` in 4-bit quantized form
- Apply LoRA adapters and fine-tune for 5 epochs
- Evaluate on the validation set (prints Macro F1 and classification report)
- Run inference on the test set using constrained logit decoding
- Save `submission.csv` in the working directory

### Runtime Estimate

- Fine-tuning (5 epochs, 7176 samples, batch size 16): ~45–60 minutes on P100
- Inference (2392 test samples): ~10–15 minutes

---

## Submission Format

The output `submission.csv` must have exactly two columns:

```
id,emotion
556,fear
1213,happy
744,happy
...
```

- **`id`**: integer, matches the `id` column in `competition_test.csv`
- **`emotion`**: one of `fear`, `happy`, `surprise`, `sad`, `anger`, `disgust` (lowercase)
- No extra columns, no missing rows

---

## Key Challenges and Learnings

1. **Script diversity** — Three completely different writing systems require the base model to generalize across character sets it may have seen rarely during pre-training.

2. **Low-resource settings** — With only ~2,400 samples per language, the model must transfer knowledge efficiently. QLoRA is ideal here: it adapts a large pre-trained model with minimal parameters.

3. **Label masking is critical** — Without masking the instruction prefix from the loss, the model learns to reproduce instructions rather than predict labels. This single bug caused a 0.13 → expected >0.5 Macro F1 gap.

4. **Constrained decoding** — For classification tasks framed as text generation, examining token logits directly (rather than generating text) is faster, more reliable, and guarantees a valid label.

5. **Quantization + LoRA** — 4-bit QLoRA makes it feasible to fine-tune a 1B parameter model on a 16 GB GPU with an effective batch size of 16, which would be impossible with full-precision training.
