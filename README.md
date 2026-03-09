# Secondary Structure Element (SSE) Prediction

A two-phase sanity check for protein secondary structure prediction using CNN and Transformer models.

## Data

The dataset (`secondary_structure.train.csv`, `secondary_structure.valid.csv`, `secondary_structure.test.csv`) is sourced from the [ProteinBERT](https://github.com/nadavbra/protein_bert) project.

Each CSV contains:
- `seq`: amino acid sequence
- `label`: per-residue secondary structure label (`0` = Coil, `1` = Strand, `2` = Helix)

The data files are copied into the `data/` folder directly from the ProteinBERT repository.

## Project Structure

```
sse/
├── data/                          # Symlinked data from ProteinBERT
│   ├── secondary_structure.train.csv
│   ├── secondary_structure.valid.csv
│   └── secondary_structure.test.csv
├── sample/                        # Modular sanity-check code
│   ├── config.py                  # Device, paths, vocab & label constants
│   ├── dataset.py                 # Tokenization, SSEDataset, collate_fn
│   ├── models.py                  # CNNBaseline, TransformerEncoderSSE, DecoderOnlySSE
│   ├── train.py                   # Training loop, evaluation, run_experiment
│   └── main.py                    # End-to-end experiment runner
├── sample.py                      # Original monolithic script
└── full.py                        # Full training script
```

## Usage

Run the sanity check from the `sse/` directory:

```bash
python -m sample.main
```

### Two-Phase Test

**Phase 1 — CNN Baseline**: A simple 1D CNN that should overfit a small sample (50 sequences) quickly. If this fails, the data pipeline is broken.

**Phase 2 — Transformer**: A Transformer Encoder (or Decoder-Only) with warmup + cosine decay scheduling. If Phase 1 passes but Phase 2 fails, the model config needs tuning.

## Device Support

Automatically selects the best available device: CUDA > MPS (Apple Silicon) > CPU.

## Models

| Model | Description |
|---|---|
| `CNNBaseline` | 3-layer 1D CNN, fast convergence baseline |
| `TransformerEncoderSSE` | Pre-norm Transformer Encoder with learnable positional embeddings |
| `DecoderOnlySSE` | Causal (decoder-only) variant with triangular mask |
