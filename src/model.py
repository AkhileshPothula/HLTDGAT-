import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class DualGATClassifier(nn.Module):
    def __init__(self, doc_in=384, label_in=384, hid=256, num_labels=20, heads=4, dropout=0.2):
        super().__init__()
        self.doc_proj = nn.Sequential(nn.Linear(doc_in, hid), nn.ReLU(), nn.Dropout(dropout))
        self.label_gat1 = GATConv(label_in, hid, heads=heads, concat=False, dropout=dropout)
        self.label_gat2 = GATConv(hid, hid, heads=1, concat=False, dropout=dropout)
        self.match_proj = nn.Linear(hid, hid)
        self.bias = nn.Parameter(torch.zeros(num_labels))
        self.dropout = nn.Dropout(dropout)

    def forward(self, doc_emb, label_x, label_edge_index):
        d = self.doc_proj(doc_emb)
        lbl = F.relu(self.label_gat1(label_x, label_edge_index))
        lbl = F.relu(self.label_gat2(lbl, label_edge_index))
        q = self.match_proj(d)
        scores = torch.matmul(q, lbl.T) + self.bias.unsqueeze(0)
        probs = torch.sigmoid(scores)
        return probs, scores
