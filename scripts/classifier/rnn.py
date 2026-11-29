import torch
import torch.nn as nn

class RNNHead(nn.Module):
    """Tái dựng cấu trúc phân loại GRU khớp với config lưu trong gru_640d.pt."""

    def __init__(self, input_size, proj_size, hidden_size, num_layers, rnn_type, use_bidirectional):
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.LayerNorm(input_size),
            nn.Linear(input_size, proj_size),
            nn.GELU(),
            nn.Dropout(0.3),
        )
        rnn_class = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_class(
            input_size=proj_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=use_bidirectional,
            dropout=0.3 if num_layers > 1 else 0.0,
        )
        pooled_size = hidden_size * (2 if use_bidirectional else 1) * 2
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_size),
            nn.Dropout(0.4),
            nn.Linear(pooled_size, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, features):
        hidden = self.input_layer(features)
        seq_out, _ = self.rnn(hidden)
        mean_pool = seq_out.mean(dim=1)
        max_pool = seq_out.max(dim=1).values
        pooled = torch.cat([mean_pool, max_pool], dim=1)
        return self.classifier(pooled)