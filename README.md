# E3-Rec-TM+

Efficient Explainable Recommendation Framework with:
- Contrastive item pretraining
- Sparse transformer user encoding
- Adaptive mutual-information routing
- Lightweight GNN smoothing
- Meta-adapter cold-start modulation
- Information-Bottleneck objective with ranking + KL + MI proxy + routing entropy terms

## Project layout

```
E3-Rec-TM+/
├── data/
│   ├── raw/
│   └── processed/
├── configs/
│   ├── config.yaml
│   └── kaggle_gpu.yaml
├── models/
├── losses/
├── training/
├── utils/
├── tests/
├── main.py
└── revert.txt
```

## Setup

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python main.py --config configs\config.yaml --force-preprocess --run-tag local
```

Outputs:
- `data/processed/*.pkl`
- `checkpoints/*.pt`
- `results/<timestamp>_<tag>/summary.json`
- `results/<timestamp>_<tag>/claim_report.json`
- `results/latest/*`

## Tests

```powershell
.\.venv\Scripts\python -m pytest -q
```

## Visualizations

Generate run-wise plots:

```powershell
.\.venv\Scripts\python visualization\visualization.py --results-dir results --output-dir visualization\run_wise
```

Outputs include:
- `visualization/run_wise/<run_id>/test_metrics.png`
- `visualization/run_wise/<run_id>/efficiency.png`
- `visualization/run_wise/<run_id>/preprocess.png`
- `visualization/run_wise/cross_run_trend.png`

## Defensibility notes

- Performance/efficiency claims are tied to values inside `results/latest/summary.json`.
- Trade-off superiority is evaluated against a dense baseline using the explicit score definition in `summary.json`.
- `data.fraction` in config controls training subset size, so full-dataset training is not required.
- Kaggle reproducibility is supported via `configs/kaggle_gpu.yaml` and deterministic seeds.
