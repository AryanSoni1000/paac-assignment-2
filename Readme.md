# Density Matrix Reconstruction using Physics-Informed Machine Learning

This project presents a machine learning approach for reconstructing quantum density matrices from measurement data while strictly enforcing physical constraints. The work is carried out as part of Assignment 2 of the QCG × PaAC Open Project (Winter 2025–2026).

---

## 1. Objective

The primary objective is to reconstruct a valid quantum density matrix ρ from limited measurement data using a neural network model. The reconstructed density matrix must satisfy the following physical constraints:

- Hermitian
- Positive Semi-Definite (PSD)
- Unit Trace

These constraints are enforced analytically rather than through soft penalties.

---

## 2. Key Idea: Cholesky-Based Constraint Enforcement

Instead of predicting the density matrix directly, the model predicts a lower triangular matrix **L**.  
The density matrix is reconstructed as:

\[
\rho = \frac{LL^T}{\mathrm{Tr}(LL^T)}
\]

This guarantees physical validity by construction:
- PSD is ensured by matrix multiplication
- Hermiticity follows from symmetry
- Unit trace is enforced via normalization

---

## 3. Model Overview

- Model Type: Fully Connected Neural Network (MLP)
- Input: Measurement expectation values
- Output: Flattened lower triangular matrix L (16 values for a 4×4 system)

## 4. Dataset Generation

No external dataset is used.

- Random valid density matrices are generated programmatically
- Measurement data is computed using selected Pauli observables:
  - ⟨Z ⊗ Z⟩
  - ⟨Z ⊗ I⟩
  - ⟨I ⊗ Z⟩

The dataset is generated on-the-fly during training.

---

## 5. Training

From the project root directory, run:

```bash
python -m src.train


## 6. Evaluation Metrics

The model is evaluated using the following metrics:

Approximate Quantum Fidelity
Trace Distance
Measures distinguishability between reconstructed and true density matrices

Inference Latency
Average time taken per reconstruction

Mean values are reported over a test set.

## 7. Results Summary

Physical validity of reconstructed density matrices is strictly maintained

Mean trace distance remains low, indicating reasonable reconstruction quality

Inference latency is very small (on the order of milliseconds), demonstrating efficiency

Lower fidelity values are expected due to limited measurement observables, making the reconstruction problem underdetermined.

## 8. Reproducibility

Detailed step-by-step instructions for reproducing the results are provided in:

docs/replication_guide.md

## 9. AI Attribution

This project used AI tools for assistance in debugging, code structuring, and documentation drafting.
Full disclosure is provided in:

AI_USAGE.md

## 10. Hardware Notes

The model is lightweight and can be trained on a standard CPU

GPU acceleration is not required

Inference latency is measured on CPU


