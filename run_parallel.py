"""
Parallel sample training — runs CNN, Transformer Encoder, and Decoder-Only
simultaneously, each on its own GPU.

Usage:
  srun -p gpu -w vision --gres=gpu:4 python run_parallel.py
  python run_parallel.py   # falls back to CPU if no GPUs
"""

import os
import sys
import io
import time
import multiprocessing as mp
from datetime import datetime

import pandas as pd
import torch
from torch.utils.data import DataLoader

from sample.config import SAMPLE_SIZE, BATCH_SIZE, VOCAB_SIZE, NUM_CLASSES, PAD_IDX

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
from sample.dataset import SSEDataset, collate_fn
from sample.models import CNNBaseline, TransformerEncoderSSE, DecoderOnlySSE
from sample.train import run_experiment, predict_sequence


# ── Per-process worker ────────────────────────────────────────────────────────

def worker(rank, gpu_id, model_name, result_queue, log_dir):
    """Train one model on gpu_id, stream logs to file, put results in queue."""

    # Redirect this process's stdout to a per-model log file
    log_path = os.path.join(log_dir, f"{model_name.replace(' ', '_')}.log")
    log_file = open(log_path, 'w', buffering=1)

    class Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                try:
                    s.write(data)
                    s.flush()
                except Exception:
                    pass
        def flush(self):
            for s in self.streams:
                try: s.flush()
                except Exception: pass

    sys.stdout = Tee(sys.__stdout__, log_file)

    # ── Device ────────────────────────────────────────────────
    if torch.cuda.is_available() and gpu_id < torch.cuda.device_count():
        device = torch.device(f'cuda:{gpu_id}')
    else:
        device = torch.device('cpu')

    print(f"[{model_name}] Starting on {device}")

    # ── Data ──────────────────────────────────────────────────
    train_df_full = pd.read_csv(os.path.join(DATA_DIR, 'secondary_structure.train.csv'), dtype={'label': str})
    train_df = train_df_full.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
    valid_df = train_df.copy()

    train_loader = DataLoader(SSEDataset(train_df), batch_size=BATCH_SIZE,
                              shuffle=True,  collate_fn=collate_fn, num_workers=0)
    valid_loader = DataLoader(SSEDataset(valid_df), batch_size=BATCH_SIZE,
                              shuffle=False, collate_fn=collate_fn, num_workers=0)

    # ── Model ─────────────────────────────────────────────────
    if model_name == 'CNN Baseline':
        model = CNNBaseline(
            vocab_size=VOCAB_SIZE, d_model=128,
            num_classes=NUM_CLASSES, pad_idx=PAD_IDX
        ).to(device)
        num_epochs, lr, use_warmup = 100, 1e-3, False

    elif model_name == 'Transformer Encoder':
        model = TransformerEncoderSSE(
            vocab_size=VOCAB_SIZE, d_model=128, nhead=8, num_layers=4,
            dim_feedforward=512, dropout=0.0,
            num_classes=NUM_CLASSES, pad_idx=PAD_IDX
        ).to(device)
        num_epochs, lr, use_warmup = 200, 5e-4, True

    else:  # Decoder-Only
        from sample.models import DecoderOnlySSE
        model = DecoderOnlySSE(
            vocab_size=VOCAB_SIZE, d_model=128, nhead=8, num_layers=4,
            dim_feedforward=512, dropout=0.0,
            num_classes=NUM_CLASSES, pad_idx=PAD_IDX
        ).to(device)
        num_epochs, lr, use_warmup = 200, 5e-4, True

    # ── Train ─────────────────────────────────────────────────
    t0 = time.time()
    history = run_experiment(
        model, f"[{model_name}]", train_loader, valid_loader,
        num_epochs=num_epochs, lr=lr, use_warmup=use_warmup, device=device
    )
    elapsed = time.time() - t0

    best_acc   = max(history['train_acc'])
    final_acc  = history['train_acc'][-1]
    best_loss  = min(history['train_loss'])

    # ── Sample predictions ────────────────────────────────────
    train_df_pred = pd.read_csv(os.path.join(DATA_DIR, 'secondary_structure.train.csv'), dtype={'label': str})
    train_df_pred = train_df_pred.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)

    predictions = []
    print(f"\n--- Sample Predictions [{model_name}] ---\n")
    for i in range(min(5, len(train_df_pred))):
        seq = train_df_pred['seq'].iloc[i]
        true_label = train_df_pred['label'].iloc[i]
        true_ss = ''.join({'0': 'C', '1': 'E', '2': 'H'}[c] for c in true_label)
        pred_ss = predict_sequence(model, seq, device)
        match = sum(a == b for a, b in zip(pred_ss, true_ss))
        total = len(true_ss)
        predictions.append((i, seq, true_ss, pred_ss, match, total))
        print(f"Seq {i}: ({match}/{total} = {match/total:.1%})")
        print(f"  Seq:  {seq[:70]}{'...' if len(seq)>70 else ''}")
        print(f"  True: {true_ss[:70]}{'...' if len(true_ss)>70 else ''}")
        print(f"  Pred: {pred_ss[:70]}{'...' if len(pred_ss)>70 else ''}")
        print()

    print(f"[{model_name}] Done. Best train acc: {best_acc:.4f}  ({elapsed:.1f}s)")

    sys.stdout = sys.__stdout__
    log_file.close()

    result_queue.put({
        'model':       model_name,
        'device':      str(device),
        'history':     history,
        'best_acc':    best_acc,
        'final_acc':   final_acc,
        'best_loss':   best_loss,
        'elapsed':     elapsed,
        'predictions': predictions,
        'log_path':    log_path,
    })


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    started_at = datetime.now()
    timestamp  = started_at.strftime('%Y%m%d_%H%M%S')
    log_dir    = os.path.join('logs', f'parallel_{timestamp}')
    os.makedirs(log_dir, exist_ok=True)

    n_gpus = torch.cuda.device_count()
    print(f"Started : {started_at.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"GPUs    : {n_gpus} available")
    print(f"Log dir : {log_dir}")
    print()

    models = [
        (0, 'CNN Baseline',       0 % max(n_gpus, 1)),
        (1, 'Transformer Encoder',1 % max(n_gpus, 1)),
        (2, 'Decoder-Only',       2 % max(n_gpus, 1)),
    ]

    ctx = mp.get_context('spawn')
    result_queue = ctx.Queue()
    processes = []

    for rank, model_name, gpu_id in models:
        p = ctx.Process(
            target=worker,
            args=(rank, gpu_id, model_name, result_queue, log_dir),
            name=model_name,
        )
        p.start()
        processes.append(p)
        print(f"  Spawned [{model_name}] → GPU {gpu_id}")

    print()
    for p in processes:
        p.join()

    # ── Collect results ───────────────────────────────────────
    results = {}
    while not result_queue.empty():
        r = result_queue.get()
        results[r['model']] = r

    finished_at = datetime.now()
    total_elapsed = finished_at - started_at

    # ── Console summary ───────────────────────────────────────
    print(f"\n{'='*65}")
    print(f"  PARALLEL TRAINING SUMMARY")
    print(f"  Total wall time: {total_elapsed}")
    print(f"{'='*65}")
    for name, r in results.items():
        status = "PASS" if r['best_acc'] >= 0.95 else ("PARTIAL" if r['best_acc'] >= 0.70 else "FAIL")
        print(f"  {name:<22s}  best={r['best_acc']:.4f}  final={r['final_acc']:.4f}"
              f"  t={r['elapsed']:.0f}s  [{status}]")
    print(f"{'='*65}\n")

    # ── Save markdown results ─────────────────────────────────
    md_path = os.path.join(log_dir, 'results.md')

    def status(acc):
        if acc >= 0.95: return "PASS"
        if acc >= 0.70: return "PARTIAL"
        return "FAIL"

    with open(md_path, 'w') as f:
        f.write(f"# SSE Parallel Sample Training Results\n\n")
        f.write(f"**Date:** {started_at.strftime('%Y-%m-%d %H:%M:%S')}  \n")
        f.write(f"**GPUs available:** {n_gpus}  \n")
        f.write(f"**Total wall time:** {total_elapsed}  \n")
        f.write(f"**Sample size:** {SAMPLE_SIZE} sequences  \n\n")

        f.write(f"## Summary\n\n")
        f.write(f"| Model | Device | Best Train Acc | Final Train Acc | Best Train Loss | Time (s) | Status |\n")
        f.write(f"|---|---|---|---|---|---|---|\n")
        for name in ['CNN Baseline', 'Transformer Encoder', 'Decoder-Only']:
            if name not in results:
                continue
            r = results[name]
            f.write(f"| {name} | {r['device']} | {r['best_acc']:.4f} | {r['final_acc']:.4f} "
                    f"| {r['best_loss']:.4f} | {r['elapsed']:.0f} | {status(r['best_acc'])} |\n")

        for name in ['CNN Baseline', 'Transformer Encoder', 'Decoder-Only']:
            if name not in results:
                continue
            r = results[name]
            f.write(f"\n## {name}\n\n")
            f.write(f"| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |\n")
            f.write(f"|---|---|---|---|---|\n")
            h = r['history']
            n = len(h['train_loss'])
            for i, (tl, ta, vl, va) in enumerate(zip(
                h['train_loss'], h['train_acc'], h['val_loss'], h['val_acc']
            ), 1):
                if i <= 5 or i % 20 == 0 or i == n:
                    f.write(f"| {i} | {tl:.4f} | {ta:.4f} | {vl:.4f} | {va:.4f} |\n")

            f.write(f"\n### Sample Predictions\n\n")
            for i, seq, true_ss, pred_ss, match, total in r['predictions']:
                f.write(f"**Seq {i}** — {match}/{total} ({match/total:.1%} correct)\n\n")
                f.write(f"```\n")
                f.write(f"Seq:  {seq[:80]}{'...' if len(seq)>80 else ''}\n")
                f.write(f"True: {true_ss[:80]}{'...' if len(true_ss)>80 else ''}\n")
                f.write(f"Pred: {pred_ss[:80]}{'...' if len(pred_ss)>80 else ''}\n")
                f.write(f"```\n\n")

        f.write(f"## Logs\n\n")
        for name, r in results.items():
            f.write(f"- [{name}]({os.path.basename(r['log_path'])})\n")

    print(f"Results → {md_path}")
    print(f"Logs    → {log_dir}/")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
