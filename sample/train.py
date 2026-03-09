import time
import math
import torch
import torch.nn.functional as F
from .config import NUM_CLASSES, LABEL_PAD
from .dataset import encode_seq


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
                   use_warmup=False, device=None):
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
