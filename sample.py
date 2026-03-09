"""
SSE Sanity Check — Small Sample Test
=====================================
Two-phase test:
  Phase 1: CNN baseline (proves data pipeline works)
  Phase 2: Transformer (with proper warmup)

If Phase 1 works but Phase 2 doesn't, the Transformer config needs tuning.
If Phase 1 fails, the data pipeline is broken.
"""

# ============================================================
# CELL 1: Setup & Imports
# ============================================================
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import math

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================
# CELL 2: Data Loading — SMALL SAMPLE
# ============================================================
DATA_DIR = './'  # change to '/content/data' on Colab if needed

SAMPLE_SIZE = 50

train_df_full = pd.read_csv(os.path.join(DATA_DIR, 'secondary_structure.train.csv'))
train_df = train_df_full.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
valid_df = train_df.copy()

print(f"Sample size: {len(train_df)} sequences")
print(f"Seq lengths: min={train_df['seq'].str.len().min()}, "
      f"max={train_df['seq'].str.len().max()}, "
      f"mean={train_df['seq'].str.len().mean():.0f}")

# ============================================================
# CELL 3: Tokenization & Dataset
# ============================================================
ALL_AAS = 'ACDEFGHIKLMNPQRSTUVWXY'
SPECIAL_TOKENS = {'<PAD>': 0, '<UNK>': 1}
AA_TO_IDX = {aa: i + len(SPECIAL_TOKENS) for i, aa in enumerate(ALL_AAS)}
VOCAB_SIZE = len(SPECIAL_TOKENS) + len(ALL_AAS)
PAD_IDX = SPECIAL_TOKENS['<PAD>']
UNK_IDX = SPECIAL_TOKENS['<UNK>']

NUM_CLASSES = 3
LABEL_PAD = -1


def encode_seq(seq):
    return [AA_TO_IDX.get(aa, UNK_IDX) for aa in seq]


def encode_label(label_str):
    return [int(c) for c in label_str]


class SSEDataset(Dataset):
    def __init__(self, df):
        self.seqs = df['seq'].tolist()
        self.labels = df['label'].tolist()

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq_ids = encode_seq(self.seqs[idx])
        label_ids = encode_label(self.labels[idx])
        return torch.tensor(seq_ids, dtype=torch.long), torch.tensor(label_ids, dtype=torch.long)


def collate_fn(batch):
    seqs, labels = zip(*batch)
    max_len = max(len(s) for s in seqs)

    padded_seqs = torch.full((len(seqs), max_len), PAD_IDX, dtype=torch.long)
    padded_labels = torch.full((len(seqs), max_len), LABEL_PAD, dtype=torch.long)
    attention_mask = torch.zeros(len(seqs), max_len, dtype=torch.bool)

    for i, (s, l) in enumerate(zip(seqs, labels)):
        padded_seqs[i, :len(s)] = s
        padded_labels[i, :len(l)] = l
        attention_mask[i, :len(s)] = True

    return padded_seqs, padded_labels, attention_mask

# ============================================================
# CELL 4: Model Definitions
# ============================================================

# --- CNN Baseline (simple, should overfit easily) ---
class CNNBaseline(nn.Module):
    """1D CNN baseline — if this can't overfit, the data pipeline is broken."""
    def __init__(self, vocab_size, d_model=128, num_classes=3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.conv1 = nn.Conv1d(d_model, 256, kernel_size=7, padding=3)
        self.conv2 = nn.Conv1d(256, 256, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(256, 256, kernel_size=3, padding=1)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, src, attention_mask):
        x = self.embedding(src)            # (B, L, D)
        x = x.transpose(1, 2)             # (B, D, L) for conv1d
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.transpose(1, 2)             # (B, L, D)
        return self.classifier(x)


# --- Transformer Encoder (with learnable pos embeddings + pre-norm) ---
class TransformerEncoderSSE(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=8, num_layers=4,
                 dim_feedforward=512, dropout=0.1, num_classes=3, pad_idx=0,
                 max_len=1024):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.embed_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='gelu',
            norm_first=True  # Pre-norm: more stable training
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.pos_embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[PAD_IDX].zero_()
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, src, attention_mask):
        B, L = src.shape
        positions = torch.arange(L, device=src.device).unsqueeze(0).expand(B, L)
        padding_mask = ~attention_mask

        x = self.embedding(src) + self.pos_embedding(positions)
        x = self.embed_norm(x)
        x = self.embed_dropout(x)
        x = self.transformer_encoder(x, src_key_padding_mask=padding_mask)
        return self.classifier(x)


# --- Decoder-Only (causal) ---
class DecoderOnlySSE(nn.Module):
    def __init__(self, vocab_size, d_model=128, nhead=8, num_layers=4,
                 dim_feedforward=512, dropout=0.1, num_classes=3, pad_idx=0,
                 max_len=1024):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.embed_dropout = nn.Dropout(dropout)
        self.embed_norm = nn.LayerNorm(d_model)

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='gelu',
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.pos_embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[PAD_IDX].zero_()
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, src, attention_mask):
        B, L = src.shape
        positions = torch.arange(L, device=src.device).unsqueeze(0).expand(B, L)
        padding_mask = ~attention_mask
        causal_mask = torch.triu(torch.ones(L, L, device=src.device), diagonal=1).bool()

        x = self.embedding(src) + self.pos_embedding(positions)
        x = self.embed_norm(x)
        x = self.embed_dropout(x)
        x = self.transformer(x, mask=causal_mask, src_key_padding_mask=padding_mask)
        return self.classifier(x)

# ============================================================
# CELL 5: Training & Evaluation
# ============================================================
def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    total_correct = 0
    total_tokens = 0

    for seqs, labels, mask in loader:
        seqs, labels, mask = seqs.to(device), labels.to(device), mask.to(device)
        optimizer.zero_grad()
        logits = model(seqs, mask)
        loss = F.cross_entropy(logits.view(-1, NUM_CLASSES), labels.view(-1), ignore_index=LABEL_PAD)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        n_tokens = mask.sum().item()
        total_loss += loss.item() * n_tokens
        preds = logits.argmax(dim=-1)
        total_correct += ((preds == labels) & mask).sum().item()
        total_tokens += n_tokens

    return total_loss / total_tokens, total_correct / total_tokens


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    total_correct = 0
    total_tokens = 0

    for seqs, labels, mask in loader:
        seqs, labels, mask = seqs.to(device), labels.to(device), mask.to(device)
        logits = model(seqs, mask)
        loss = F.cross_entropy(logits.view(-1, NUM_CLASSES), labels.view(-1), ignore_index=LABEL_PAD)
        total_loss += loss.item() * mask.sum().item()
        preds = logits.argmax(dim=-1)
        total_correct += ((preds == labels) & mask).sum().item()
        total_tokens += mask.sum().item()

    return total_loss / total_tokens, total_correct / total_tokens


def predict_sequence(model, seq, device):
    model.eval()
    seq_ids = torch.tensor([encode_seq(seq)], dtype=torch.long, device=device)
    mask = torch.ones_like(seq_ids, dtype=torch.bool)
    with torch.no_grad():
        logits = model(seq_ids, mask)
        preds = logits.argmax(dim=-1)[0].cpu().tolist()
    ss_map = {0: 'C', 1: 'E', 2: 'H'}
    return ''.join(ss_map[p] for p in preds[:len(seq)])


def run_experiment(model, name, train_loader, valid_loader, num_epochs, lr,
                   use_warmup=False, device=device):
    """Run training loop, return history."""
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'='*70}")
    print(f"  {name}")
    print(f"  Parameters: {n_params:,} | Epochs: {num_epochs} | LR: {lr}")
    print(f"{'='*70}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    scheduler = None
    if use_warmup:
        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * num_epochs
        warmup_steps = steps_per_epoch * 10  # 10 epochs warmup

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        print(f"  Warmup: {warmup_steps} steps ({warmup_steps // steps_per_epoch} epochs), "
              f"then cosine decay")

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    print(f"\n{'Epoch':>5s} | {'Train Loss':>10s} {'Train Acc':>10s} | "
          f"{'Val Loss':>10s} {'Val Acc':>10s} | {'Time':>6s} | Status")
    print("-" * 75)

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_acc = evaluate(model, valid_loader, device)
        elapsed = time.time() - t0

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if train_acc >= 0.95:
            status = "OVERFIT OK"
        elif train_acc >= 0.80:
            status = "learning..."
        elif train_acc >= 0.50:
            status = "warming up"
        else:
            status = ""

        if epoch <= 5 or epoch % 20 == 0 or epoch == num_epochs or "OK" in status:
            print(f"{epoch:5d} | {train_loss:10.4f} {train_acc:10.4f} | "
                  f"{val_loss:10.4f} {val_acc:10.4f} | {elapsed:5.1f}s | {status}")

        if train_acc >= 0.98:
            print(f"\n  >> {train_acc:.4f} — stopping early, architecture works!")
            break

    final_acc = history['train_acc'][-1]
    print(f"\n  Result: Train acc = {final_acc:.4f}", end="")
    if final_acc >= 0.90:
        print(" -> PASS")
    elif final_acc >= 0.60:
        print(" -> PARTIAL (learning but slow)")
    else:
        print(" -> FAIL")

    return history

# ============================================================
# CELL 6: Create DataLoaders
# ============================================================
BATCH_SIZE = 8

train_dataset = SSEDataset(train_df)
valid_dataset = SSEDataset(valid_df)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn, num_workers=0)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)

# ============================================================
# CELL 7: Phase 1 — CNN Baseline (proves data pipeline works)
# ============================================================
cnn_model = CNNBaseline(
    vocab_size=VOCAB_SIZE, d_model=128, num_classes=NUM_CLASSES, pad_idx=PAD_IDX
).to(device)

cnn_history = run_experiment(
    cnn_model, "Phase 1: CNN Baseline", train_loader, valid_loader,
    num_epochs=100, lr=1e-3, use_warmup=False
)

# ============================================================
# CELL 8: Phase 2 — Transformer Encoder (with warmup)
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
    num_epochs=200, lr=5e-4, use_warmup=True
)

# ============================================================
# CELL 9: Summary & Verdict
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
# CELL 10: Sample Predictions (from best model)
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
# CELL 11: Plot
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
