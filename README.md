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

Place the CSV files in the `data/` directory:

```
data/
├── secondary_structure.train.csv
├── secondary_structure.valid.csv
└── secondary_structure.test.csv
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
├── logs/                          # Training logs and results (auto-created)
├── sample.py                      # Original monolithic sanity-check script
├── full.py                        # Full training script (CNN, 50 epochs)
├── run_parallel.py                # Parallel training runner (3 models × 3 GPUs)
├── run_sample.sh                  # SLURM srun launcher
├── environment.yml                # Conda environment definition
└── requirements.txt               # Pip dependencies
```

## Usage

### Parallel sanity check on GPU cluster (recommended)

Runs all three models simultaneously, each on its own GPU, via SLURM:

```bash
bash run_sample.sh
```

This submits to the `gpu` partition on node `vision` with 4 GPUs:

```bash
srun -p gpu -w vision --gres=gpu:4 --ntasks=1 --cpus-per-task=8 --mem=32G \
    ~/miniconda3/envs/sse_prediction/bin/python run_parallel.py
```

Logs and a markdown results summary are saved under `logs/parallel_<timestamp>/`.

### Sequential sanity check (local / CPU)

```bash
python -m sample.main
```

### Full training

```bash
python full.py
```

The best model checkpoint is saved as `best_sse_cnn.pt` in the working directory.

## Parallel Training

`run_parallel.py` spawns three independent processes, one per model, each pinned to its own GPU:

| Process | Model | GPU | Epochs | LR | Scheduler |
|---|---|---|---|---|---|
| 0 | CNN Baseline | GPU 0 | 100 | 1e-3 | None |
| 1 | Transformer Encoder | GPU 1 | 200 | 5e-4 | Linear warmup + cosine |
| 2 | Decoder-Only | GPU 2 | 200 | 5e-4 | Linear warmup + cosine |

Each process streams its own log to `logs/parallel_<timestamp>/<ModelName>.log`. After all processes finish, a combined `results.md` is written with:
- Summary table (best/final accuracy, training time, pass/fail status)
- Per-epoch training history for each model
- Sample predictions from each model

## Models

| Model | Description |
|---|---|
| `CNNBaseline` | 3-layer 1D CNN, fast convergence baseline |
| `SSECNN` | Deeper 1D CNN with dropout, used for full training |
| `TransformerEncoderSSE` | Pre-norm Transformer Encoder with learnable positional embeddings |
| `DecoderOnlySSE` | Causal (decoder-only) variant with triangular causal mask |

## Device Support

Automatically selects the best available device per process: CUDA (by GPU index) > CPU fallback.
