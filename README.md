HLT_DGAT_RealTime
==================
This repository contains a reproduction of a Label-Aware Dual Graph Attention Network (HLT-DGAT)
for hierarchical multi-label text classification on synthetic tourism reviews.

Files:
- src/create_data.py      : generate synthetic dataset (data/synthetic_tourism.csv)
- src/utils.py            : label hierarchy helpers
- src/model.py            : DualGATClassifier model
- src/train.py            : training script (produces data/best_model.pt)
- src/inference.py        : inference example
- data/                   : created dataset and label hierarchy

How to run (recommended in Colab or a machine with PyTorch & PyG):
1. Install requirements and PyG as per your CUDA version.
2. python src/create_data.py
3. python src/train.py --epochs 8
4. python src/inference.py
