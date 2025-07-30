# GNN-PNM Permeability

**An End-to-End Differentiable, Graph Neural Network–Embedded Pore Network Model for Permeability Prediction**

This project develops a physics-inspired machine learning framework that integrates graph neural networks (GNNs) and pore network modeling (PNM) for predicting bulk permeability from pore-scale structures.

## 🔍 Key Features

- **GNN for Conductance Prediction**: Learns pore-throat conductance directly from the pore graph structure.
- **Pore Network Solver**: Uses the predicted conductances in a traditional pore network model to compute bulk permeability.
- **End-to-End Differentiability**: Employs a discrete adjoint for backpropagation through the physics-based solver, enabling training from bulk data alone.
- **Interpretability via Gradients**: Performs node-level sensitivity analysis to reveal how individual pore features influence permeability.

## 🏗️ Project Structure

```bash
src/
├── gnn_model.py       # Defines the GNN
├── pnm_solver.py      # Pore network flow solver
├── adjoint_utils.py   # Discrete adjoint functions
├── train.py           # Training routine
└── evaluate.py        # Testing + interpretability
