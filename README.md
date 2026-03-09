# Secondary Structure Element (SSE) Prediction

A two-phase sanity check for protein secondary structure prediction using CNN and Transformer models.

## Setup

### 1. Create the conda environment

```bash
conda env create -f environment.yml
conda activate sse_prediction
```

Or install directly with pip:

```bash
pip install -r requirements.txt
```

### 2. Prepare the data

Place the CSV files in the project root (or the `data/` directory and update `DATA_DIR` in the scripts):

```
secondary_structure.train.csv
secondary_structure.valid.csv
secondary_structure.test.csv
```

The dataset is sourced from the [ProteinBERT](https://github.com/nadavbra/protein_bert) project. Each CSV contains:
- `seq`: amino acid sequence
- `label`: per-residue secondary structure label (`0` = Coil, `1` = Strand, `2` = Helix)

The data files are copied into the `data/` folder directly from the ProteinBERT repository.


## Project Structure

```
sse_prediction/
├── data/                          # Data files (CSV)
│   ├── secondary_structure.train.csv
│   ├── secondary_structure.valid.csv
│   └── secondary_structure.test.csv
├── sample/                        # Modular sanity-check code
│   ├── config.py                  # Device, paths, vocab & label constants
│   ├── dataset.py                 # Tokenization, SSEDataset, collate_fn
│   ├── models.py                  # CNNBaseline, TransformerEncoderSSE, DecoderOnlySSE
│   ├── train.py                   # Training loop, evaluation, run_experiment
│   └── main.py                    # End-to-end experiment runner
├── sample.py                      # Original monolithic sanity-check script
├── full.py                        # Full training script (CNN, 50 epochs)
├── environment.yml                # Conda environment definition
└── requirements.txt               # Pip dependencies
```

## Usage

### Sanity check (small sample, fast)

```bash
python -m sample.main
```

### Full training

```bash
python full.py
```

The best model checkpoint is saved as `best_sse_cnn.pt` in the working directory.

## Scripts

### `sample.py` / `sample/` — Two-Phase Sanity Check

Runs on 50 randomly sampled training sequences to verify the data pipeline and architecture before full training.

**Phase 1 — CNN Baseline**: A simple 1D CNN that should overfit the small sample quickly (target train accuracy ≥ 95%). If this fails, the data pipeline is broken.

**Phase 2 — Transformer**: A Transformer Encoder (or Decoder-Only) with linear warmup + cosine decay. If Phase 1 passes but Phase 2 fails, the model config needs tuning.

### `full.py` — Full CNN Training

Trains the `SSECNN` model on the full dataset for 50 epochs using:
- AdamW optimizer with weight decay
- OneCycleLR scheduler (10% warmup, cosine annealing)
- Gradient clipping (max norm 1.0)

Outputs per-epoch loss/accuracy, saves the best checkpoint, and reports test-set metrics with a confusion matrix.

## Models

| Model | Description |
|---|---|
| `CNNBaseline` | 3-layer 1D CNN, fast convergence baseline |
| `SSECNN` | Deeper 1D CNN with dropout, used for full training |
| `TransformerEncoderSSE` | Pre-norm Transformer Encoder with learnable positional embeddings |
| `DecoderOnlySSE` | Causal (decoder-only) variant with triangular mask |

## Device Support

Automatically selects the best available device: CUDA > CPU.
