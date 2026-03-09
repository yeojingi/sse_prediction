"""
Protein Secondary Structure Prediction using CNN
==================================================
Copy-paste into Google Colab cells (split at # CELL markers).
Predicts per-residue secondary structure: 0=Coil, 1=Strand, 2=Helix

Uses stacked 1D convolutions with increasing receptive field.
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ============================================================
# CELL 2: Data Loading
# ============================================================
DATA_DIR = './'  # change to '/content/data' on Colab if needed

train_df = pd.read_csv(os.path.join(DATA_DIR, 'secondary_structure.train.csv'))
valid_df = pd.read_csv(os.path.join(DATA_DIR, 'secondary_structure.valid.csv'))
test_df  = pd.read_csv(os.path.join(DATA_DIR, 'secondary_structure.test.csv'))

print(f"Train: {len(train_df)}, Valid: {len(valid_df)}, Test: {len(test_df)}")
print(f"Example seq:   {train_df['seq'].iloc[0][:60]}...")
print(f"Example label: {train_df['label'].iloc[0][:60]}...")

# ============================================================
# CELL 3: Tokenization & Dataset
# ============================================================
ALL_AAS = 'ACDEFGHIKLMNPQRSTUVWXY'
SPECIAL_TOKENS = {'<PAD>': 0, '<UNK>': 1}
AA_TO_IDX = {aa: i + len(SPECIAL_TOKENS) for i, aa in enumerate(ALL_AAS)}
VOCAB_SIZE = len(SPECIAL_TOKENS) + len(ALL_AAS)
PAD_IDX = SPECIAL_TOKENS['<PAD>']
UNK_IDX = SPECIAL_TOKENS['<UNK>']

NUM_CLASSES = 3  # 0=Coil, 1=Strand, 2=Helix
LABEL_PAD = -1   # ignored in loss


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
# CELL 4: CNN Model
# ============================================================
class SSECNN(nn.Module):
    """
    1D CNN for per-residue SSE prediction.

    Architecture:
      Embedding -> stacked Conv1d + ReLU + Dropout -> classifier

    Same simple design that overfits in the sanity check,
    just with dropout for full-data training.
    """
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256,
                 dropout=0.1, num_classes=3, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.convs = nn.Sequential(
            nn.Conv1d(embed_dim, hidden_dim, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, src, attention_mask):
        x = self.embedding(src)              # (B, L, E)
        x = x.transpose(1, 2)               # (B, E, L)
        x = self.convs(x)                   # (B, H, L)
        x = x.transpose(1, 2)               # (B, L, H)
        logits = self.classifier(x)          # (B, L, C)
        return logits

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

        logits_flat = logits.view(-1, NUM_CLASSES)
        labels_flat = labels.view(-1)
        loss = F.cross_entropy(logits_flat, labels_flat, ignore_index=LABEL_PAD)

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
        logits_flat = logits.view(-1, NUM_CLASSES)
        labels_flat = labels.view(-1)
        loss = F.cross_entropy(logits_flat, labels_flat, ignore_index=LABEL_PAD)

        total_loss += loss.item() * mask.sum().item()
        preds = logits.argmax(dim=-1)
        total_correct += ((preds == labels) & mask).sum().item()
        total_tokens += mask.sum().item()

    return total_loss / total_tokens, total_correct / total_tokens


# ============================================================
# CELL 6: Dashboard
# ============================================================
try:
    from IPython.display import display, clear_output
    import matplotlib.pyplot as plt
    IN_NOTEBOOK = True
except ImportError:
    IN_NOTEBOOK = False


def print_dashboard(history, epoch, num_epochs, epoch_time, best_val_acc, lr):
    print(f"\n{'='*80}")
    print(f"  EPOCH {epoch}/{num_epochs}  |  LR: {lr:.2e}  |  "
          f"Time: {epoch_time:.1f}s  |  Best Val Acc: {best_val_acc:.4f}")
    print(f"{'='*80}")
    print(f"  {'Metric':<20s} {'Train':>12s} {'Valid':>12s} {'Delta':>12s}")
    print(f"  {'-'*56}")

    tl, vl = history['train_loss'][-1], history['val_loss'][-1]
    ta, va = history['train_acc'][-1], history['val_acc'][-1]

    print(f"  {'Loss':<20s} {tl:>12.4f} {vl:>12.4f} {vl - tl:>+12.4f}")
    print(f"  {'Accuracy':<20s} {ta:>12.4f} {va:>12.4f} {va - ta:>+12.4f}")

    if len(history['val_loss']) >= 2:
        prev_vl = history['val_loss'][-2]
        prev_va = history['val_acc'][-2]
        print(f"  {'-'*56}")
        print(f"  {'Val Loss change':<20s} {'':>12s} {'':>12s} {vl - prev_vl:>+12.4f}")
        print(f"  {'Val Acc  change':<20s} {'':>12s} {'':>12s} {va - prev_va:>+12.4f}")
    print(f"{'='*80}\n")


def plot_live_dashboard(history):
    if not IN_NOTEBOOK:
        return
    clear_output(wait=True)

    epochs = range(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))

    axes[0].plot(epochs, history['train_loss'], 'b-o', markersize=3, label='Train')
    axes[0].plot(epochs, history['val_loss'], 'r-o', markersize=3, label='Valid')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history['train_acc'], 'b-o', markersize=3, label='Train')
    axes[1].plot(epochs, history['val_acc'], 'r-o', markersize=3, label='Valid')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Per-residue Accuracy'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, history['lr'], 'g-o', markersize=3)
    axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('Learning Rate')
    axes[2].set_title('LR Schedule'); axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

# ============================================================
# CELL 7: Hyperparameters
# ============================================================
EMBED_DIM = 128
HIDDEN_DIM = 256
DROPOUT = 0.2

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50
WEIGHT_DECAY = 1e-2

# ============================================================
# CELL 8: Create DataLoaders & Model
# ============================================================
train_dataset = SSEDataset(train_df)
valid_dataset = SSEDataset(valid_df)
test_dataset  = SSEDataset(test_df)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn, num_workers=0)
valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)

model = SSECNN(
    vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM, hidden_dim=HIDDEN_DIM,
    dropout=DROPOUT, num_classes=NUM_CLASSES, pad_idx=PAD_IDX
).to(device)

n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Model: SSECNN (3 conv layers, kernels 7/5/3)")
print(f"Trainable parameters: {n_params:,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

steps_per_epoch = len(train_loader)
total_steps = steps_per_epoch * NUM_EPOCHS

scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=LEARNING_RATE, total_steps=total_steps,
    pct_start=0.1, anneal_strategy='cos'
)

# ============================================================
# CELL 9: Training Loop
# ============================================================
best_val_acc = 0.0
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}

for epoch in range(1, NUM_EPOCHS + 1):
    t0 = time.time()
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, scheduler, device)
    val_loss, val_acc = evaluate(model, valid_loader, device)
    epoch_time = time.time() - t0

    current_lr = optimizer.param_groups[0]['lr']

    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    history['lr'].append(current_lr)

    saved = ""
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'best_sse_cnn.pt')
        saved = " << saved"

    if IN_NOTEBOOK:
        plot_live_dashboard(history)
    print_dashboard(history, epoch, NUM_EPOCHS, epoch_time, best_val_acc, current_lr)
    if saved:
        print(f"  >> New best model saved (val_acc={val_acc:.4f}){saved}")

# ============================================================
# CELL 10: Test Evaluation
# ============================================================
model.load_state_dict(torch.load('best_sse_cnn.pt', map_location=device))
test_loss, test_acc = evaluate(model, test_loader, device)
print(f"\nTest Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")

# ============================================================
# CELL 11: Per-class Metrics & Confusion Matrix
# ============================================================
CLASS_NAMES = {0: 'Coil', 1: 'Strand', 2: 'Helix'}

all_preds = []
all_labels = []

model.eval()
with torch.no_grad():
    for seqs, labels, mask in test_loader:
        seqs, labels, mask = seqs.to(device), labels.to(device), mask.to(device)
        logits = model(seqs, mask)
        preds = logits.argmax(dim=-1)

        for i in range(len(seqs)):
            length = mask[i].sum().item()
            all_preds.extend(preds[i, :length].cpu().tolist())
            all_labels.extend(labels[i, :length].cpu().tolist())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

print("\nPer-class accuracy:")
for c in range(NUM_CLASSES):
    mask_c = all_labels == c
    if mask_c.sum() > 0:
        acc_c = (all_preds[mask_c] == c).mean()
        print(f"  {CLASS_NAMES[c]:6s} (class {c}): {acc_c:.4f}  ({mask_c.sum()} residues)")

print("\nConfusion Matrix (rows=true, cols=pred):")
conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
for t, p in zip(all_labels, all_preds):
    conf[t, p] += 1

header = "        " + "  ".join(f"{CLASS_NAMES[c]:>6s}" for c in range(NUM_CLASSES))
print(header)
for t in range(NUM_CLASSES):
    row = f"{CLASS_NAMES[t]:>6s}  " + "  ".join(f"{conf[t, p]:>6d}" for p in range(NUM_CLASSES))
    print(row)

# ============================================================
# CELL 12: Final Training Curves
# ============================================================
try:
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], 'b-o', markersize=3, label='Train')
    ax1.plot(epochs, history['val_loss'], 'r-o', markersize=3, label='Valid')
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
    ax1.set_title('Loss'); ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history['train_acc'], 'b-o', markersize=3, label='Train')
    ax2.plot(epochs, history['val_acc'], 'r-o', markersize=3, label='Valid')
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy')
    ax2.set_title('Per-residue Accuracy'); ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
except ImportError:
    print("matplotlib not available, skipping plots.")

# ============================================================
# CELL 13: Predict on a single sequence
# ============================================================
def predict_sequence(model, seq, device):
    """Predict secondary structure for a single amino acid sequence."""
    model.eval()
    seq_ids = torch.tensor([encode_seq(seq)], dtype=torch.long, device=device)
    mask = torch.ones_like(seq_ids, dtype=torch.bool)

    with torch.no_grad():
        logits = model(seq_ids, mask)
        preds = logits.argmax(dim=-1)[0].cpu().tolist()

    ss_map = {0: 'C', 1: 'E', 2: 'H'}
    return ''.join(ss_map[p] for p in preds[:len(seq)])


print("\n--- Sample Predictions ---\n")
for i in range(min(5, len(test_df))):
    seq = test_df['seq'].iloc[i]
    true_label = test_df['label'].iloc[i]
    true_ss = ''.join({'0': 'C', '1': 'E', '2': 'H'}[c] for c in true_label)
    pred_ss = predict_sequence(model, seq, device)

    match = sum(a == b for a, b in zip(pred_ss, true_ss))
    total = len(true_ss)

    print(f"Seq {i}: ({match}/{total} = {match/total:.1%} correct)")
    print(f"  Seq:  {seq[:70]}{'...' if len(seq)>70 else ''}")
    print(f"  True: {true_ss[:70]}{'...' if len(true_ss)>70 else ''}")
    print(f"  Pred: {pred_ss[:70]}{'...' if len(pred_ss)>70 else ''}")
    print()
