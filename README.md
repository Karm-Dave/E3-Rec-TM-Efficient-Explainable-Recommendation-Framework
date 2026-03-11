<div align="center">

<h1>⚡ E3-ReCTM</h1>
<p><em>Entropy-regularized, Evidence-fused, Efficient Retrieval with Contrastive-Transformer Matching</em></p>

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research-orange?style=flat-square)]()

**A modular, production-grade sequential recommendation system combining sparse transformers, graph neural networks, information-bottleneck training, and adaptive MI-based routing.**

</div>

---

## 📌 Overview

E3-ReCTM tackles the core challenge of **next-product recommendation** by fusing four complementary signals:

| Signal | Module | Purpose |
|--------|--------|---------|
| Sequential intent | `SparseTransformer` | Encode ordered user history |
| Co-occurrence structure | `GNN` | Smooth product representations via graph |
| Fast adaptation | `MetaAdapter` | Adapt to sparse / cold users |
| Representation fusion | `MIRouter` | Adaptively weight all signals |

Training is governed by a multi-objective loss: **ranking + KL compression + MI proxy + routing entropy**, with optional contrastive pretraining for product embeddings.

<!-- ---

## 🗺️ System Diagram

![System Diagram](image.png) -->

---

## 🏗️ Repository Structure

```
recsys/
│
├── main.py                     # Entry point — config, seed, preprocess gate, train
│
├── models/
│   ├── e3_rectm.py             # Top-level model composer
│   ├── item_encoder.py         # Product embedding encoder
│   ├── user_encoder.py         # Sequential user encoder (wraps sparse transformer)
│   ├── sparse_transformer.py   # Sparse-attention transformer backbone
│   ├── gnn.py                  # Graph smoothing (co-occurrence GNN)
│   ├── meta_adapter.py         # Meta-learning adapter for fast user adaptation
│   └── mi_router.py            # Mutual-information adaptive fusion / router
│
├── training/
│   ├── trainer.py              # Batch loop, neg sampling, grad clipping, checkpointing
│   └── evaluator.py            # Full-ranking eval — HR@K / NDCG@K / MRR@K
│
├── losses/
│   ├── info_bottleneck.py      # KL compression + MI proxy terms
│   ├── ranking.py              # BPR / sampled softmax ranking loss
│   └── contrastive.py          # Contrastive pretraining for product representations
│
└── utils/
    ├── preprocess.py           # Raw log ingestion → filtered sequences → train/val/test splits
    ├── graph.py                # Windowed co-visitation → normalized sparse adjacency
    └── metrics.py              # HR@K, NDCG@K, MRR@K
```

---

## 🔄 End-to-End Pipeline

### 1 · Run Entry & Global Setup
`main.py` loads config, sets seed and device (`cpu` / `cuda`), checks for cached artifacts, and gates preprocessing before launching training.

### 2 · Raw Event Ingestion
`utils/preprocess.py` normalises raw event logs into interaction tuples:
```
(user, product, timestamp, score)
```
Any event source is compatible as long as those four fields are present.

### 3 · Filtering & Sequence Construction
Preprocessing applies configurable filters:
- Score threshold
- Minimum interactions per user / per product
- Optional user subsampling (`fraction`)

Then it:
- Maps raw IDs → contiguous integers
- Sorts interactions chronologically per user
- Builds per-user product sequences
- Creates `train / val / test` splits via **chronological leave-last**

**Saved artifacts:** `id_maps.pkl`, `sequences.pkl`, `train.pkl`, `val.pkl`, `test.pkl`, `stats.json`

### 4 · Graph Preparation
`utils/graph.py` builds a sparse **product co-occurrence graph** from user sequences using a sliding window over co-visited products, then normalises it for message passing.

### 5 · Model Assembly
`models/e3_rectm.py` composes the full model from five sub-modules:

```
Raw history
    │
    ▼
[ItemEncoder]          ← product ID → dense embedding
    │
    ▼
[UserEncoder]          ← SparseTransformer over history embeddings
    │
    ├──▶ [GNN]         ← graph-smoothed product context
    │
    ├──▶ [MetaAdapter]  ← fast adaptation for sparse/cold users
    │
    └──▶ [MIRouter]    ← fuses all signals → final user vector
                              │
                              ▼
                     dot-product scores → top-N recs
```

### 6 · Training Objective
Multi-objective loss combining:

| Term | File | Role |
|------|------|------|
| Ranking loss | `losses/ranking.py` | Positive product vs. sampled negatives |
| KL compression | `losses/info_bottleneck.py` | Bottleneck regularisation on latent `(μ, logvar)` |
| MI proxy | `losses/info_bottleneck.py` | Preserve task-relevant mutual information |
| Routing entropy | `models/mi_router.py` | Regularise router to avoid mode collapse |

> Optional: contrastive pretraining (`losses/contrastive.py`) warms up product representations before main training.

### 7 · Batch Training Loop
`training/trainer.py` orchestrates:
1. Load processed data → padded history batches
2. Sample negatives per user
3. Forward pass → `logits + IB stats`
4. Backward pass + gradient clipping
5. Per-epoch validation
6. Early stopping + **best-validation checkpoint** selection

### 8 · Full-Ranking Evaluation
`training/evaluator.py` scores each user against **all products**, masks seen history, and reports:

```
HR@K  ·  NDCG@K  ·  MRR@K
```

via `utils/metrics.py`.

### 9 · Single-User Prediction Flow

```
user history (product IDs)
        │
        ▼  embed
  [ItemEncoder]
        │
        ▼  encode sequential intent
  [SparseTransformer]
        │
        ▼  refine with graph + meta context
  [GNN + MetaAdapter]
        │
        ▼  adaptive fusion
    [MIRouter]  →  user vector  u
        │
        ▼  dot product
  scores: u · E  (E = all product embeddings)
        │
        ▼  mask seen products
  top-N unseen products  →  recommendations
```

---

## ⚙️ Configuration & Quickstart

### Installation
```bash
git clone https://github.com/<your-org>/recsys.git
cd recsys
pip install -r requirements.txt
```

### Run
```bash
python main.py --config configs/default.yaml
```

### Key Config Fields
```yaml
device: cuda          # or cpu
seed: 42

data:
  score_threshold: 3.0
  min_user_interactions: 5
  min_item_interactions: 10
  user_fraction: 1.0    # subsampling; 1.0 = all users

model:
  embed_dim: 128
  num_heads: 4
  num_layers: 2
  dropout: 0.1

training:
  epochs: 100
  batch_size: 512
  lr: 1e-3
  grad_clip: 1.0
  patience: 10          # early stopping
  neg_samples: 50

loss:
  lambda_kl: 0.01
  lambda_mi: 0.1
  lambda_entropy: 0.001
  contrastive_pretrain: true

eval:
  k_values: [5, 10, 20]
```

---

## 📊 Forward Pass Tensor Map

| Tensor | Shape | Meaning |
|--------|-------|---------|
| `histories` | `(B, L)` | Padded product-ID sequences per user |
| `mask` | `(B, L)` | `1` = real token, `0` = padding |
| `pos_logits` | `(B,)` | Score for the true next product |
| `neg_logits` | `(B, N)` | Scores for `N` sampled negative products |
| `mu` | `(B, D)` | Mean of latent bottleneck distribution |
| `logvar` | `(B, D)` | Log-variance of bottleneck distribution |
| `route_entropy` | `(B,)` | Per-user entropy of the router's mixture weights |

---

## 📁 Outputs

```
checkpoints/
└── best_model.pt             # Best validation checkpoint

results/
├── <run_id>/
│   ├── summary.json          # Metrics, config snapshot, runtime
│   └── claim_report.json     # Per-metric detailed results
└── latest/                   # Symlink → most recent run
```

---

## 📐 Evaluation Protocol

- **Split:** Chronological leave-last (last interaction = test, second-last = val)
- **Candidate set:** Full product catalogue (no sampling)
- **History masking:** All products seen in training are excluded from scoring
- **Metrics:** HR@K, NDCG@K, MRR@K for K ∈ {5, 10, 20}

---

## 🔬 Design Decisions

<details>
<summary><strong>Why sparse attention?</strong></summary>

User histories can be long and noisy. Sparse attention focuses compute on the most relevant positions, reducing complexity from O(L²) to O(L log L) while preserving sequential inductive bias.

</details>

<details>
<summary><strong>Why Information Bottleneck?</strong></summary>

IB training forces the user representation to compress away noisy history details while retaining only the signal predictive of the next product — improving generalisation to cold or noisy users.

</details>

<details>
<summary><strong>Why a learnable router?</strong></summary>

Different users require different signal blends — a power user benefits more from graph co-occurrence, while a cold user relies on meta-adaptation. The MI router learns this balance per user dynamically.

</details>

---

<div align="center">
<sub>Built with PyTorch · Designed for research and production recommendation systems</sub>
</div>