import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, n_features, hidden, layers, n_day_features=0, dropout=0):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden, num_layers=layers, dropout=dropout, batch_first=True, bias=True)
        self.head = nn.Linear(in_features=hidden+n_day_features, out_features=1, bias=True)
    
    def forward(self, xb, xd):
        out, _ = self.lstm(xb)                          # out: (B, 60, hidden)
        last = out[:, -1, :]                            # (B, hidden): the last day of the window
        return self.head(torch.cat([last, xd], dim=1))  # (B, hidden+n_day_features)
