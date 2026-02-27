# GastroMoE-Ultra: Mixture-of-Experts for Cross-Cell Line Gene Expression Prediction

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![RDKit](https://img.shields.io/badge/RDKit-2022.03+-green.svg)](https://www.rdkit.org/)
[![License-MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**GastroMoE-Ultra** is an advanced deep learning framework designed to predict transcriptomic responses (L1000 landmark genes) following drug perturbations. By leveraging a **Mixture-of-Experts (MoE)** architecture and **Transfer Learning**, it effectively bridges the gap between general cell line data (e.g., MCF7) and specific gastrointestinal cancer environments.



---

## 🚀 Key Features

### 1. Mixture-of-Experts (MoE) Architecture
Unlike standard MLP models, GastroMoE-Ultra utilizes **6 independent Expert networks**. A learned **Gating Network** dynamically calculates weights for each expert based on the input molecule and dosage, allowing the model to "specialize" in different chemical spaces or biological response patterns.

### 2. Dual-Level Feature Engineering
* **Molecular Fingerprints**: 2048-bit Morgan Fingerprints (Radius 2) capturing structural motifs.
* **Physicochemical Descriptors**: Integration of LogP (lipophilicity), MolWt (size), TPSA (polarity), H-Bond Donors/Acceptors, and Molar Refractivity.
* **Dosage Encoding**: Log-transformed dosage inputs processed through a dedicated SiLU-activated Encoder.

### 3. Gene-Specific Attention Mechanism
Each expert is equipped with a **Squeeze-and-Excitation (SE)** style attention module. This allows the model to re-weight the 978 landmark genes dynamically, focusing on the most relevant biological pathways for a given perturbation.

### 4. Optimized Training Pipeline
* **Phase 1 (Pre-training)**: Large-scale training on source domain data (MCF7) to learn general chemical-biological interactions.
* **Phase 2 (Fine-tuning)**: Targeted training on colorectal cancer cell lines (SW948, HCT116, NCIH508) with ultra-low learning rates to preserve learned weights.

---

## 📂 Project Structure

```text
.
├── data_utils.py       # Data parsing, RDKit feature extraction, and Dataset definitions
├── model.py            # MoE, Expert, and Encoder class architectures
├── main.py             # Training orchestrator, loss functions, and evaluation logic
├── Drugs_metadata.csv  # Mapping file for pert_id to Canonical SMILES
├── MCF7+++++++.csv     # Source domain dataset (CSV format)
└── TARGET_CELLS.csv    # Here you can choose to use the three datasets provided by me, or your own dataset.
```
## 🛠 Installation & Setup

### 1. Prerequisites
- **Python 3.8+**
- **CUDA-enabled GPU** (Recommended for training speed)
- **Conda or Pip** for environment management

### 2. Environment Configuration
Install the required scientific and bioinformatic libraries:
```bash
# Create a virtual environment (optional)
pip install torch pandas numpy rdkit scikit-learn scipy joblib
```
### 3. Use
```bash
python main.py
```

## Contact
If you have any questions, please feel free to contact me via the email or address provided in the paper. I hope you enjoy using this tool.# README
# README
