import numpy as np
import torch
from src.model import DualGATClassifier
try:
    from src.utils import build_label_index, detect_places_in_text, detect_places_ner, detect_activity_categories, chunk_text_for_pairing
    from src.model import DualGATClassifier
except ModuleNotFoundError:
    import os, sys
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from utils import build_label_index, detect_places_in_text, detect_places_ner, detect_activity_categories, chunk_text_for_pairing
    from model import DualGATClassifier
from pathlib import Path
DATA_DIR = Path("data")
_CACHED = {"model": None, "embedder": None, "label_x": None, "edge_index": None, "label2idx": None, "idx2label": None}

def load_model(device=None):
    if _CACHED["model"] is not None:
        return (_CACHED["model"], _CACHED["embedder"], _CACHED["label_x"],
                _CACHED["edge_index"], _CACHED["label2idx"], _CACHED["idx2label"], _CACHED["pc_pairs"]) 
    # Always load on CPU to avoid meta-tensor device issues
    device = torch.device("cpu")
    label2idx, idx2label, pc_pairs = build_label_index("data/label_hierarchy.json")
    L = len(label2idx)
    label_emb = np.load(DATA_DIR / "label_embeddings.npy")
    label_edge_index = np.load(DATA_DIR / "label_edge_index.npy", allow_pickle=True)
    # Lazy import to avoid heavy transformers import at server startup
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    # Instantiate model on CPU and load weights, using assign=True to replace any meta parameters
    model = DualGATClassifier(doc_in=label_emb.shape[1], label_in=label_emb.shape[1], hid=256, num_labels=L, heads=4)
    state = torch.load(DATA_DIR / "best_model.pt", map_location=device)
    try:
        model.load_state_dict(state, assign=True)
    except TypeError:
        # Older Torch versions do not support assign; fall back to standard load_state_dict
        model.load_state_dict(state)
    model.eval()
    _CACHED.update({
        "model": model,
        "embedder": embedder,
        "label_x": torch.tensor(label_emb, dtype=torch.float),
        "edge_index": torch.tensor(label_edge_index, dtype=torch.long),
        "label2idx": label2idx,
        "idx2label": idx2label,
        "pc_pairs": pc_pairs,
    })
    return (_CACHED["model"], _CACHED["embedder"], _CACHED["label_x"],
            _CACHED["edge_index"], _CACHED["label2idx"], _CACHED["idx2label"], _CACHED["pc_pairs"]) 

def predict_review(text, threshold=0.5):
    model, embedder, label_x, label_edge_index, label2idx, idx2label, pc_pairs = load_model()
    device = next(model.parameters()).device
    vec = embedder.encode([text])[0]
    with torch.no_grad():
        doc = torch.tensor(vec, dtype=torch.float).unsqueeze(0).to(device)
        probs, logits = model(doc, label_x.to(device), label_edge_index.to(device))
        probs = probs.cpu().numpy()[0]
    preds = [idx2label[i] for i,p in enumerate(probs) if p>=threshold]
    return preds, probs

def predict_review_strict(text, threshold=0.5, strict_destinations=False):
    preds, probs = predict_review(text, threshold)
    if not strict_destinations:
        return preds, probs
    # Keep activities as-is; filter destinations to those detected in text via gazetteer or NER
    ACTIVITY_SET = {"Outdoor","Cultural","Religious","Nature","Adventure","Leisure"}
    # Activities come from model preds; destinations come from detection (even if model didn't predict)
    activities = [p for p in preds if p in ACTIVITY_SET]
    detected_list = list(dict.fromkeys(detect_places_in_text(text) + detect_places_ner(text)))
    return activities + detected_list, probs

def predict_labels(text, threshold=0.5, use_ner=True):
    # Always include detected destinations together with activity categories
    preds, probs = predict_review(text, threshold)
    ACTIVITY_SET = {"Outdoor","Cultural","Religious","Nature","Adventure","Leisure"}
    # Prefer keyword-detected categories; also include model-predicted ones
    detected_cats = detect_activity_categories(text)
    activities = list(dict.fromkeys(detected_cats + [p for p in preds if p in ACTIVITY_SET]))
    detected_dests = list(dict.fromkeys(detect_places_in_text(text) + (detect_places_ner(text) if use_ner else [])))
    return activities + detected_dests, probs

def predict_activity_destination_pairs(text, threshold=0.3, use_ner=True):
    # Model-based prediction for labels
    preds, probs = predict_review(text, threshold=threshold)
    # Heuristic chunking to align activities with destinations present in text
    chunks = chunk_text_for_pairing(text)
    pairs = []
    ACTIVITY_SET = {"Outdoor","Cultural","Religious","Nature","Adventure","Leisure"}
    for ch in chunks:
        detected_cats = detect_activity_categories(ch)
        # Prefer keyword-detected categories; do not filter by model predictions
        acts = detected_cats if detected_cats else [a for a in preds if a in ACTIVITY_SET]
        # Prefer destinations detected in text; combine gazetteer + optional NER
        dests = list(dict.fromkeys(detect_places_in_text(ch) + (detect_places_ner(ch) if use_ner else [])))
        # Pair strictly when both are present
        m = min(len(acts), len(dests))
        for i in range(m):
            a = acts[i]
            d = dests[i]
            if not pairs or pairs[-2:] != [a, d]:
                pairs.extend([a, d])
    return pairs, preds, probs

if __name__ == "__main__":
    review = "The monastery in Tawang felt very spiritual."
    pairs, preds, probs = predict_activity_destination_pairs(review, threshold=0.2, use_ner=False)
    print("Ordered pairs:", pairs)
    labels, _ = predict_labels(review, threshold=0.2, use_ner=False)
    print("All labels:", labels)
