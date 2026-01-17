import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score
import argparse
from pathlib import Path
import json
import matplotlib.pyplot as plt
try:
    from src.utils import build_label_index
    from src.model import DualGATClassifier
except ModuleNotFoundError:
    import os, sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from utils import build_label_index
    from model import DualGATClassifier

DATA_DIR = Path("data")

class TourismDataset(Dataset):
    def __init__(self, csv_path, label2idx, embedder):
        df = pd.read_csv(csv_path)
        self.texts = df["text"].tolist()
        self.labels_raw = df["labels"].fillna("").tolist()
        self.label2idx = label2idx
        self.embedder = embedder
        print("Computing embeddings (this may take a while)...")
        self.doc_emb = self.embedder.encode(self.texts, show_progress_bar=True)
        L = len(label2idx)
        self.Y = np.zeros((len(self.texts), L), dtype=int)
        for i, labstr in enumerate(self.labels_raw):
            if not isinstance(labstr, str) or labstr.strip() == "":
                continue
            labs = labstr.split("|")
            for lab in labs:
                if lab in label2idx:
                    self.Y[i, label2idx[lab]] = 1

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        x = torch.tensor(self.doc_emb[idx], dtype=torch.float)
        y = torch.tensor(self.Y[idx].astype(float), dtype=torch.float)
        return x, y


def hierarchical_loss(pc_pairs, probs):
    if len(pc_pairs) == 0:
        return torch.tensor(0.0, device=probs.device)
    loss = 0.0
    for p, c in pc_pairs:
        loss = loss + torch.clamp(probs[:, c] - probs[:, p], min=0.0).mean()
    return loss / max(1, len(pc_pairs))


def evaluate(model, dl, label_x, label_edge_index, device, threshold=0.3):
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            probs, _ = model(x, label_x.to(device), label_edge_index.to(device))
            preds.append(probs.cpu().numpy())
            trues.append(y.numpy())
    preds = np.vstack(preds)
    trues = np.vstack(trues)
    y_pred = (preds >= threshold).astype(int)
    micro = f1_score(trues, y_pred, average='micro', zero_division=0)
    macro = f1_score(trues, y_pred, average='macro', zero_division=0)
    return {"micro_f1": micro, "macro_f1": macro}

def _compute_epoch_loss(model, dl, label_x, label_edge_index, pc_pairs, device):
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            y = y.to(device)
            probs, _ = model(x, label_x.to(device), label_edge_index.to(device))
            bce = F.binary_cross_entropy(probs, y)
            hier = hierarchical_loss(pc_pairs, probs)
            loss = bce + 0.5 * hier
            total += loss.item() * x.size(0)
            n += x.size(0)
    return total / max(1, n)

def collect_probs(model, dl, label_x, label_edge_index, device):
    model.eval()
    probs_all = []
    y_all = []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            probs, _ = model(x, label_x.to(device), label_edge_index.to(device))
            probs_all.append(probs.cpu().numpy())
            y_all.append(y.numpy())
    return np.vstack(probs_all), np.vstack(y_all)

def tune_thresholds_on_val(probs, y_true, idx2label):
    thresholds = np.arange(0.20, 0.51, 0.05)
    best_global = 0.30
    best_macro = -1
    for t in thresholds:
        y_pred = (probs >= t).astype(int)
        macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        if macro > best_macro:
            best_macro = macro
            best_global = float(t)

    # Type-specific thresholds: activities vs destinations
    ACTIVITY_SET = {"Outdoor","Cultural","Religious","Nature","Adventure","Leisure"}
    lab_names = [idx2label[i] for i in range(len(idx2label))]
    is_activity = np.array([1 if n in ACTIVITY_SET else 0 for n in lab_names], dtype=bool)
    is_dest = ~is_activity

    def best_for_mask(mask):
        if mask.sum() == 0:
            return best_global
        best_t = best_global
        best_m = -1
        for t in thresholds:
            y_pred = np.zeros_like(y_true)
            y_pred[:, mask] = (probs[:, mask] >= t).astype(int)
            # keep others at global for mixed evaluation
            y_pred[:, ~mask] = (probs[:, ~mask] >= best_global).astype(int)
            m = f1_score(y_true, y_pred, average='macro', zero_division=0)
            if m > best_m:
                best_m = m
                best_t = float(t)
        return best_t

    t_act = best_for_mask(is_activity)
    t_dst = best_for_mask(is_dest)
    return {"global": best_global, "activity": t_act, "destination": t_dst}


def main(args):
    # Generate synthetic data if missing
    if not (DATA_DIR / "synthetic_tourism.csv").exists():
        from src.create_data import generate_samples
        generate_samples(2000)

    label2idx, idx2label, pc_pairs = build_label_index("data/label_hierarchy.json")
    L = len(label2idx)

    # Sentence embeddings
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    label_names = [idx2label[i] for i in range(L)]
    label_emb = embedder.encode(label_names)
    np.save(DATA_DIR / "label_embeddings.npy", label_emb)

    # Build label edge index
    edges = []
    for p, c in pc_pairs:
        edges.append([p, c])
        edges.append([c, p])
    edge_index = np.array(edges).T if edges else np.zeros((2, 0), dtype=np.int64)
    np.save(DATA_DIR / "label_edge_index.npy", edge_index)

    # Dataset and dataloaders
    ds = TourismDataset(DATA_DIR / "synthetic_tourism.csv", label2idx, embedder)
    N = len(ds)
    idx = np.arange(N)
    np.random.shuffle(idx)
    train_idx = idx[:int(0.8 * N)]
    val_idx = idx[int(0.8 * N):int(0.9 * N)]
    test_idx = idx[int(0.9 * N):]

    train_ds = torch.utils.data.Subset(ds, train_idx)
    val_ds = torch.utils.data.Subset(ds, val_idx)
    test_ds = torch.utils.data.Subset(ds, test_idx)

    # 🔹 Reduced batch sizes for small data
    train_dl = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=32)
    test_dl = DataLoader(test_ds, batch_size=32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualGATClassifier(doc_in=ds.doc_emb.shape[1],
                              label_in=label_emb.shape[1],
                              hid=256, num_labels=L, heads=4, dropout=0.2).to(device)
    label_x = torch.tensor(label_emb, dtype=torch.float)
    label_edge_index = torch.tensor(edge_index, dtype=torch.long)

    # Compute per-label positive weights to handle imbalance: rarer labels get higher weight
    label_pos_counts = torch.tensor(ds.Y.sum(axis=0), dtype=torch.float)
    label_neg_counts = torch.tensor(N - ds.Y.sum(axis=0), dtype=torch.float)
    pos_weight = label_neg_counts / (label_pos_counts + 1e-6)
    pos_weight = torch.clamp(pos_weight, max=100.0)  # avoid extremely large weights

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    best_macro = 0.0
    tuned_thresholds = None

    # Histories for plotting
    tr_loss_hist, va_loss_hist = [], []
    tr_micro_hist, va_micro_hist = [], []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        # ensure weights are on the right device
        pos_weight_device = pos_weight.to(device)
        for x, y in train_dl:
            x = x.to(device)
            y = y.to(device)
            probs, logits = model(x, label_x.to(device), label_edge_index.to(device))
            # Weighted BCE: apply higher weight to positive examples of rare labels
            sample_weights = torch.where(y > 0, pos_weight_device, torch.ones_like(pos_weight_device))
            bce = F.binary_cross_entropy(probs, y, weight=sample_weights)
            hier = hierarchical_loss(pc_pairs, probs)
            loss = bce + 0.5 * hier
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * x.size(0)

        total_loss /= len(train_dl.dataset)
        # Evaluate F1 on val/train (micro-F1 as accuracy proxy)
        metrics = evaluate(model, val_dl, label_x, label_edge_index, device, threshold=0.3)
        tr_metrics = evaluate(model, train_dl, label_x, label_edge_index, device, threshold=0.3)
        # Validation loss for curves
        val_loss = _compute_epoch_loss(model, val_dl, label_x, label_edge_index, pc_pairs, device)
        # Save histories
        tr_loss_hist.append(total_loss)
        va_loss_hist.append(val_loss)
        tr_micro_hist.append(tr_metrics['micro_f1'])
        va_micro_hist.append(metrics['micro_f1'])
        print(f"Epoch {epoch} Loss {total_loss:.4f} Val microF1 {metrics['micro_f1']:.4f} macroF1 {metrics['macro_f1']:.4f}")

        # 🔹 Optional: print sample predictions to monitor learning
        if epoch % 5 == 0:
            x_sample, y_sample = next(iter(train_dl))
            x_sample = x_sample.to(device)
            probs, _ = model(x_sample, label_x.to(device), label_edge_index.to(device))
            print("Sample preds:", probs[0].detach().cpu().numpy())
            print("Sample true :", y_sample[0].detach().cpu().numpy())

        # Save best model based on validation macro-F1 to encourage learning all labels
        if metrics["macro_f1"] > best_macro:
            best_macro = metrics["macro_f1"]
            torch.save(model.state_dict(), DATA_DIR / "best_model.pt")

    # Load best model only if it exists
    best_model_path = DATA_DIR / "best_model.pt"
    if best_model_path.exists():
        model.load_state_dict(torch.load(best_model_path, map_location=device))
    else:
        print("Warning: best_model.pt not found, using last epoch model.")

    # Tune thresholds on validation set and save
    val_probs, val_true = collect_probs(model, val_dl, label_x, label_edge_index, device)
    tuned_thresholds = tune_thresholds_on_val(val_probs, val_true, idx2label)
    with open(DATA_DIR / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(tuned_thresholds, f, indent=2)
    print("Saved tuned thresholds:", tuned_thresholds)

    # Evaluate on test set
    thr = tuned_thresholds["global"] if tuned_thresholds else 0.3
    test_metrics = evaluate(model, test_dl, label_x, label_edge_index, device, threshold=thr)
    print("Test:", test_metrics)

    # Plot and save training curves
    (DATA_DIR / 'reports').mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12,4))
    # Accuracy-like (micro-F1)
    axes[0].plot(tr_micro_hist, label='Train Accuracy', marker='o', linewidth=1)
    axes[0].plot(va_micro_hist, label='Validation Accuracy', marker='o', linewidth=1)
    axes[0].set_title('Accuracy over Epochs')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    # Loss
    axes[1].plot(tr_loss_hist, label='Train Loss', marker='o', linewidth=1)
    axes[1].plot(va_loss_hist, label='Validation Loss', marker='o', linewidth=1)
    axes[1].set_title('Loss over Epochs')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    out_path = DATA_DIR / 'reports' / 'training_curves.png'
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved training curves to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)  # 🔹 Increase epochs
    args = parser.parse_args()
    main(args)
