# Model Working: Density Matrix Reconstruction

## 1. Problem Overview
The objective of this project is to reconstruct a valid quantum density matrix ρ from limited measurement data using a machine learning model. A valid density matrix must satisfy three physical constraints:
- Hermitian
- Positive Semi-Definite (PSD)
- Unit Trace

Directly predicting a density matrix does not guarantee these constraints. Therefore, a physics-informed approach is adopted.

---

## 2. Cholesky-Based Physical Constraint Enforcement
To strictly enforce physical validity, the model predicts a lower triangular matrix L.  
The density matrix is reconstructed as:

ρ = LLᵀ / Tr(LLᵀ)

This formulation guarantees:
- Positive Semi-Definiteness (product of a matrix with its transpose)
- Hermiticity (ρ = ρᵀ)
- Unit trace through normalization

Thus, physical constraints are enforced by construction rather than by penalty terms.

---

## 3. Dataset Generation
Random valid density matrices are generated using real-valued matrices A:

ρ = AAᵀ / Tr(AAᵀ)

Measurement data is obtained by computing expectation values of selected Pauli observables:
- ⟨Z ⊗ Z⟩
- ⟨Z ⊗ I⟩
- ⟨I ⊗ Z⟩

The input to the model is the measurement vector, while the target is the flattened lower triangular matrix L.

---

## 4. Model Architecture
A fully connected neural network (MLP) is used:

Input (measurement vector)
→ Linear(3 → 64) → ReLU  
→ Linear(64 → 128) → ReLU  
→ Linear(128 → 16)

The output corresponds to the elements of the lower triangular matrix L.

---

## 5. Training Strategy
The model is trained using Mean Squared Error (MSE) loss between the predicted and true L matrices.  
The physical reconstruction of ρ is applied only during evaluation, not during loss computation.

Optimizer: Adam  
Learning Rate: 1e-3  
Epochs: 50  

---

## 6. Evaluation Metrics

### Quantum Fidelity (Approximate)
Due to the lack of stable matrix square-root support in standard PyTorch distributions, an approximate fidelity metric is used:

F(ρ, σ) ≈ (Tr(ρσ))²

This approximation preserves relative ordering for PSD matrices and is sufficient for comparative evaluation.

---

### Trace Distance
Trace distance is computed as:

D(ρ, σ) = 1/2 · Tr|ρ − σ|

This metric quantifies distinguishability between reconstructed and true density matrices.

---

### Inference Latency
Inference latency is measured as the average forward-pass time per reconstruction, demonstrating the computational efficiency of the model.

---

## 7. Observations
Due to the limited number of measurement observables, the reconstruction problem is underdetermined. While this leads to lower fidelity values, the reconstructed density matrices remain physically valid and consistent, demonstrating the effectiveness of constraint enforcement.
