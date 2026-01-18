# Replication Guide

This document provides step-by-step instructions to reproduce the results of this project.

---

## 1. Environment Setup
Python version: 3.10+

Install required dependencies:
```bash
pip install numpy torch scipy matplotlib tqdm

## 2. Project Structure

PaAC Assignment 2/
├── src/
│   ├── data.py          # Dataset generation
│   ├── model.py         # Neural network
│   ├── train.py         # Training loop
│   ├── metrics.py       # Fidelity, trace distance, latency
│   └── __init__.py
│
├── outputs/             # Saved model weights
├── docs/                # Documentation files
└── experiment.ipynb     # Evaluation notebook

## 3. Dataset Generation

No external dataset files are required.

The dataset is generated programmatically during training. Random valid density matrices are constructed using the formulation:

      ρ=AAT/Tr(AAT)

Measurement data is obtained by computing expectation values of selected Pauli observables:

⟨Z ⊗ Z⟩

⟨Z ⊗ I⟩

⟨I ⊗ Z⟩

The input to the model is the measurement vector, and the target output is the flattened lower triangular matrix obtained via Cholesky decomposition.


## 4. Training the Model

From the project root directory, run the following command:

python -m src.train

This command performs the following steps:

Generates the training dataset

Trains the neural network

Saves the trained model weights to
outputs/model.pt


## 5. Evaluation and Metrics
After training is complete, launch Jupyter Notebook:

Open the file experiment.ipynb and run all cells sequentially to compute:

Mean Quantum Fidelity (approximate)

Mean Trace Distance

Inference Latency (time per reconstruction)

Metrics are evaluated on a randomly generated test set.


## 6. Reproducibility Notes

Results may vary slightly across runs due to random initialization.

All physical constraints (positive semi-definiteness and unit trace) are enforced analytically using Cholesky decomposition.

No post-processing or manual correction is applied to the reconstructed density matrices.


## 7.Troubleshooting

Ensure all commands are executed from the project root directory.

Verify that the src/ folder contains an __init__.py file.

When using Jupyter Notebook, restarting the kernel after modifying source files is recommended to ensure updated imports.

## 8.Hardware and Runtime Notes

The model is lightweight and can be trained on a standard CPU.

GPU acceleration is not required.

Inference latency is measured on CPU and reported in seconds.





