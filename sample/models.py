import torch
import torch.nn as nn
from .config import PAD_IDX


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
        x = torch.nn.functional.relu(self.conv1(x))
        x = torch.nn.functional.relu(self.conv2(x))
        x = torch.nn.functional.relu(self.conv3(x))
        x = x.transpose(1, 2)             # (B, L, D)
        return self.classifier(x)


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
            norm_first=True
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
