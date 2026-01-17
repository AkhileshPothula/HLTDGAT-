# Hierarchical Multi‑Label Text with GNNs and GAT (Project Guide)

This guide explains, step by step, why we use Graph Neural Networks (GNNs) instead of CNNs for label reasoning, how Graph Attention Networks (GAT) work, and how our pipeline performs Hierarchical Multi‑Label Text (HMLT) classification for tourism data.

## 1) Why GNNs here (and not plain CNN/RNN)?
- **Problem nature**
  - We classify each text into multiple labels arranged in a hierarchy (Activity categories → Destination places). Labels have dependencies (parent/child, siblings).
- **CNN/RNN/Transformer on text**
  - Great for encoding sequence/local patterns (CNN) or long dependencies (RNN/Transformer). But they do not directly model relationships among labels.
- **GNN advantage**
  - Model the label space as a graph. Nodes = labels. Edges = relations (parent↔child, symmetric). A GNN propagates information along graph edges so semantically and hierarchically related labels influence each other.
  - This is crucial in HMLT: predictions respect hierarchy better and generalize to related labels.

In this project, we still use a strong text encoder (SentenceTransformer) for document vectors, but we use a GNN over the label graph to produce structured label representations and align documents to labels.

## 2) GAT basics (Graph Attention Network)
- **Core idea**
  - For node u, instead of averaging all neighbors, compute attention weights over its neighbors v in N(u). Let h be node features.
  - e(u,v) = Attn(Wh_u, Wh_v) → softmax over neighbors → α(u,v) → weighted sum of neighbor messages.
- **Multi‑head attention**
  - Use multiple attention heads to learn diverse patterns. Outputs can be concatenated or averaged.
- **Benefits**
  - Learn which neighbors matter most (data‑driven). Handles irregular graphs and variable neighborhood sizes.

In our code, we use two GATConv layers over the label graph to yield refined label embeddings that encode hierarchical and relational information.

## 3) Our model: Dual Label‑Aware Matching (overview)
- **Inputs**
  - Document embedding `d` (from SentenceTransformer, fixed size e.g., 384‑dim).
  - Label node features `x_L` (same embedder applied to label names) and label graph edges `edge_index`.
- **Label GAT stack**
  - GATConv → ReLU → GATConv → ReLU over the label graph, producing refined label embeddings `L*`.
- **Document projection + Matching**
  - Project document `d` into the same space as `L*` (linear layer).
  - Compute scores via dot‑product `score = <q(d), L*> + bias` → sigmoid → multi‑label probabilities.
- **Why it works**
  - Labels influence each other via attention; documents are matched against a relationally‑aware label space.

## 4) Building the label graph (HMLT specifics)
- **Nodes**
  - Activity categories (Outdoor, Cultural, Religious, Nature, Adventure, Leisure) and Destination places (Indian states/cities/aliases).
- **Edges**
  - Parent↔child edges (bi‑directional) from hierarchy. Optionally add sibling/semantic edges in future.
- **Node features**
  - Sentence embeddings of label names (using the same embedder as documents). This anchors labels semantically.

## 5) Training objective
- **Binary Cross‑Entropy (BCE)**
  - Standard multi‑label loss comparing predicted probabilities to ground‑truth multi‑hot vector per sample.
- **Hierarchical consistency loss**
  - Penalizes violations where a child has higher probability than its parent. In code: clamp(probs[child] − probs[parent], 0).
- **Optimization**
  - AdamW; optional dropout; attention heads control capacity.

## 6) Inference, thresholds, and pairing
- **Thresholds**
  - Convert probabilities → labels with a decision threshold. We support global and type‑specific thresholds tuned on validation.
- **Activities vs Destinations**
  - Activities come from model scores (plus lightweight keyword fallback).
  - Destinations come from model scores AND/OR text detection (gazetteer + optional spaCy NER) so unseen places can still surface at inference.
- **Ordered pairs**
  - Split text into chunks, detect activity categories and destinations per chunk, pair them in order to return `[activity1, destination1, ...]`.

## 7) Data pipeline and synthetic generation
- **Synthetic tourism reviews**
  - Generate sentences from templates grounded in Indian places and activity categories.
- **Embeddings**
  - Documents: SentenceTransformer encodes texts (batched). Labels: names encoded once and cached.
- **Splits & metrics**
  - Train/Val/Test = 80/10/10. Report micro‑F1 and macro‑F1.

## 8) Why this scales better than pure CNN/RNN classifiers
- **Label structure awareness**
  - CNN/RNN/Transformer classifiers treat labels as independent. GNN over labels shares information across related labels → better macro‑F1, especially for rare labels.
- **Extensible**
  - New labels can be appended to the graph and retrained; label semantics come from names + graph, not only data frequency.

## 9) Practical tips
- Start with global threshold ~0.30; consider 0.40 for destinations.
- Use NER when text mentions places outside the gazetteer.
- For speed on CPU: reduce epochs, batch size; keep the process warm so models stay cached.
- For accuracy on long‑tail labels: add more synthetic samples and richer templates; retrain after updating the hierarchy.

## 10) Mapping to this repository
- Text encoder: SentenceTransformer (all‑MiniLM‑L6‑v2) for docs + labels.
- Label graph: built from `data/label_hierarchy.json` → `label_edge_index.npy`.
- Model: `src/model.py` implements DualGATClassifier.
- Training: `src/train.py` (BCE + hierarchical loss, threshold tuning saved to `data/thresholds.json`).
- Inference: `src/inference.py` (cached models; keyword/NER detection; ordered pairs; `use_ner` flag). 
- Data gen: `src/create_data.py` (India‑focused synthetic reviews).

## 11) Glossary
- **GNN**: Graph Neural Network, processes graph‑structured data.
- **GAT**: Graph Attention Network, uses attention to weigh neighbors during message passing.
- **HMLT**: Hierarchical Multi‑Label Text classification, where labels are multiple and arranged in a hierarchy.
- **Edge index**: COO‑style 2×E tensor listing source and target nodes for edges.
- **Micro‑F1 vs Macro‑F1**: Micro aggregates over all instances (dominant labels), Macro averages per label (sensitive to rare labels).
- **NER**: Named Entity Recognition, identifies entities like places (GPE/LOC) in text.

## 12) Next explorations
- Per‑label threshold tuning, calibration (Platt/Isotonic), and confidence reporting.
- Enrich the graph with additional relations (e.g., geographic proximity) and use edge weights.
- Upgrade to larger text encoders or domain‑tuned models for embeddings.

---
Use this as a conceptual map while reading the code (model.py, train.py, inference.py). It explains why the architecture choices align with HMLT and how each component contributes to performance and robustness in tourism data.
