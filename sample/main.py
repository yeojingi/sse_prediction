"""
SSE Sanity Check — Small Sample Test
=====================================
Two-phase test:
  Phase 1: CNN baseline (proves data pipeline works)
  Phase 2: Transformer (with proper warmup)

If Phase 1 works but Phase 2 doesn't, the Transformer config needs tuning.
If Phase 1 fails, the data pipeline is broken.
"""

import os
import pandas as pd
from torch.utils.data import DataLoader

from .config import DATA_DIR, SAMPLE_SIZE, BATCH_SIZE, VOCAB_SIZE, NUM_CLASSES, PAD_IDX, device
from .dataset import SSEDataset, collate_fn
from .models import CNNBaseline, TransformerEncoderSSE, DecoderOnlySSE
from .train import run_experiment, predict_sequence

# ============================================================
# Data Loading
# ============================================================
print(f"Using device: {device}")

train_df_full = pd.read_csv(os.path.join(DATA_DIR, 'secondary_structure.train.csv'))
train_df = train_df_full.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
valid_df = train_df.copy()

print(f"Sample size: {len(train_df)} sequences")
print(f"Seq lengths: min={train_df['seq'].str.len().min()}, "
      f"max={train_df['seq'].str.len().max()}, "
      f"mean={train_df['seq'].str.len().mean():.0f}")

# ============================================================
# DataLoaders
# ============================================================
train_dataset = SSEDataset(train_df)
valid_dataset = SSEDataset(valid_df)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn, num_workers=0)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)

# ============================================================
# Phase 1: CNN Baseline
# ============================================================
cnn_model = CNNBaseline(
    vocab_size=VOCAB_SIZE, d_model=128, num_classes=NUM_CLASSES, pad_idx=PAD_IDX
).to(device)

cnn_history = run_experiment(
    cnn_model, "Phase 1: CNN Baseline", train_loader, valid_loader,
    num_epochs=100, lr=1e-3, use_warmup=False, device=device
)

# ============================================================
# Phase 2: Transformer
# ============================================================
ARCHITECTURE = 'encoder'  # change to 'decoder' to test causal

if ARCHITECTURE == 'encoder':
    tf_model = TransformerEncoderSSE(
        vocab_size=VOCAB_SIZE, d_model=128, nhead=8, num_layers=4,
        dim_feedforward=512, dropout=0.0, num_classes=NUM_CLASSES, pad_idx=PAD_IDX
    ).to(device)
    arch_name = "Phase 2: Transformer Encoder (pre-norm + warmup)"
else:
    tf_model = DecoderOnlySSE(
        vocab_size=VOCAB_SIZE, d_model=128, nhead=8, num_layers=4,
        dim_feedforward=512, dropout=0.0, num_classes=NUM_CLASSES, pad_idx=PAD_IDX
    ).to(device)
    arch_name = "Phase 2: Decoder-Only (pre-norm + warmup)"

tf_history = run_experiment(
    tf_model, arch_name, train_loader, valid_loader,
    num_epochs=200, lr=5e-4, use_warmup=True, device=device
)

# ============================================================
# Summary & Verdict
# ============================================================
cnn_final = max(cnn_history['train_acc'])
tf_final = max(tf_history['train_acc'])

print(f"\n{'='*60}")
print(f"  SUMMARY")
print(f"  CNN Baseline best train acc:   {cnn_final:.4f}")
print(f"  Transformer best train acc:    {tf_final:.4f}")
print(f"{'='*60}")

if cnn_final < 0.80:
    print("  Data pipeline issue — even CNN can't learn.")
elif tf_final >= 0.90:
    print("  Both work! Transformer is ready for full training.")
    print("  Proceed to sse_transformer.py with full data.")
elif tf_final >= 0.70:
    print("  Transformer is learning. May need more epochs or tuning.")
else:
    print("  CNN works but Transformer struggles.")
    print("  Transformer may need different hyperparameters.")

# ============================================================
# Sample Predictions
# ============================================================
best_model = tf_model if tf_final >= cnn_final else cnn_model
best_name = "Transformer" if tf_final >= cnn_final else "CNN"

print(f"\n--- Sample Predictions ({best_name}) ---\n")
for i in range(min(5, len(train_df))):
    seq = train_df['seq'].iloc[i]
    true_label = train_df['label'].iloc[i]
    true_ss = ''.join({'0': 'C', '1': 'E', '2': 'H'}[c] for c in true_label)
    pred_ss = predict_sequence(best_model, seq, device)

    match = sum(a == b for a, b in zip(pred_ss, true_ss))
    total = len(true_ss)

    print(f"Seq {i}: ({match}/{total} = {match/total:.1%} correct)")
    print(f"  Seq:  {seq[:70]}{'...' if len(seq)>70 else ''}")
    print(f"  True: {true_ss[:70]}{'...' if len(true_ss)>70 else ''}")
    print(f"  Pred: {pred_ss[:70]}{'...' if len(pred_ss)>70 else ''}")
    print()

# ============================================================
# Plot
# ============================================================
try:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for hist, label in [(cnn_history, 'CNN'), (tf_history, 'Transformer')]:
        epochs = range(1, len(hist['train_acc']) + 1)
        axes[0].plot(epochs, hist['train_loss'], label=f'{label}')
        axes[1].plot(epochs, hist['train_acc'], label=f'{label}')

    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].set_title('Train Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Train Accuracy'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0.95, color='green', linestyle='--', alpha=0.5, label='Target')

    plt.suptitle(f'Overfit Test: {SAMPLE_SIZE} sequences', fontsize=13)
    plt.tight_layout()
    plt.show()
except ImportError:
    print("matplotlib not available, skipping plots.")
