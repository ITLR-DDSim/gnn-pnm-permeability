# GNN-PNM Permeability

**An End-to-End Differentiable, Graph Neural Network–Embedded Pore Network Model for Permeability Prediction**

This project implements a physics-informed deep learning framework that couples Graph Neural Networks (GNNs) with a differentiable pore network solver to infer bulk permeability directly from 3D digital rock images.

![Framework Overview](./fig/framework.png)

---

## 📁 Repository Structure

```bash
gnn-pnm-permeability/
├── src/                       # Python source code
│   ├── GNN_adjoint_training.py     # End-to-end training with adjoint gradients
│   └── graph_data_generation.py    # Generate graph data from 3D images
├── data/                     # (Empty folder – see below)
├── models/                   # (Optional: trained models saved here)
├── .gitignore
├── LICENSE
└── README.md
```

---

## 📦 Data

The raw and processed data are too large to be hosted in this repo.

📥 **Download complete training data and ground truth file from Zenodo:**  
https://zenodo.org/records/16610986

📁 This repository includes **one example image** in `data/image_0001/` to demonstrate the data structure and how to run the code.

🔗 **To use the full dataset**, please download the preprocessed data from **Zenodo** (link to be added).

After downloading, replace the example with the full dataset by extracting the archive into the `data/` folder:

```bash
data/
└── image_XXXX/
    ├── graph_data.pt
    └── network_params.npz
```

To prevent accidental commits, `data/` is listed in `.gitignore`.

---

## 🚀 Getting Started

### 1. Install Dependencies

Recommended environment:
```bash
conda create -n gnn-pnm python=3.9
conda activate gnn-pnm
pip install -r requirements.txt  # (Coming soon)
```
Dependencies include:
- PyTorch
- PyTorch Geometric
- OpenPNM
- PoreSpy
- NumPy, SciPy, tqdm

### 2. Generate Graph Data

You can skip this step if you have downloaded the preprocessed dataset from [Zenodo](https://zenodo.org/records/16610986), which already includes the necessary graph representations.

However, if you would like to generate your own graph data from raw 3D images, run:

```bash
python src/graph_data_generation.py \
    --raw_image_dir /path/to/raw_images \
    --save_path data \
    --start_index 533 \
    --end_index 4000
```

This script converts binary rock images into graph-structured data suitable for training the GNN model.

### 3. Train the GNN Model

```bash
python src/GNN_adjoint_training.py \
    --data_path data \
    --permeability_file /path/to/permeability_values.txt \
    --output_dir models \
    --num_images 2000 \
    --num_epochs 50 \
    --batch_size 4
```

This trains a GNN-based model using adjoint gradients and logs predictions.

---

## 📈 Outputs

- Trained model: `models/best_model.pth`
- Validation results: `models/validation_results_best.npz`
- Validation indices: `models/validation_image_indices.txt`

---

## 📝 License

This project is licensed under the MIT License.

---

## ✨ Acknowledgments

This project is part of the ITLR-DDSim research initiative on physics-informed machine learning for porous media.
