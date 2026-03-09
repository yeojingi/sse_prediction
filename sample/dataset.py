import torch
from torch.utils.data import Dataset
from .config import AA_TO_IDX, UNK_IDX, PAD_IDX, LABEL_PAD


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
