# Protein-Ligand Binding Affinity Prediction using Deep Learning

A complete Python project for predicting protein-ligand binding affinity using deep learning techniques. This project implements a Multilayer Perceptron (MLP) regression model that learns from protein sequences and ligand SMILES strings to predict binding affinity values.

## Project Overview

This project predicts the binding affinity between proteins and ligands, which is crucial for drug discovery and molecular design. The model uses:
- **Protein Features**: Amino Acid Composition Vector (20D)
- **Ligand Features**: RDKit Morgan Fingerprint (2048D)
- **Model**: Deep Neural Network with PyTorch

## Dataset

**Source**: Kaggle Dataset
- **Dataset ID**: `madukacharles/pdbbind-protein-ligand-binding-affinity-dataset`
- **Columns**:
  - `protein_seq`: Amino acid sequence
  - `ligand_smiles`: SMILES string representation
  - `affinity`: Binding affinity value (pKd/pKi)

The dataset is automatically downloaded using the Kaggle API when running the training script.

## Algorithm

### Feature Engineering

1. **Protein Feature Extraction**:
   - Computes normalized frequency of 20 standard amino acids
   - Output: 20-dimensional vector

2. **Ligand Feature Extraction**:
   - RDKit Morgan Fingerprint with radius=2, nBits=2048
   - Converts molecular structure to binary fingerprint
   - Output: 2048-dimensional vector

3. **Feature Fusion**:
   - Concatenates protein and ligand features
   - Final feature vector: 2068 dimensions

### Model Architecture

**Multilayer Perceptron (MLP)**:
- Input Layer: 2068 features
- Hidden Layer 1: 256 neurons → ReLU activation
- Hidden Layer 2: 128 neurons → ReLU activation
- Output Layer: 1 neuron (linear, regression)

**Training Configuration**:
- Loss Function: Mean Squared Error (MSE)
- Optimizer: Adam (learning rate = 1e-3)
- Epochs: 200
- Batch Size: 32
- Train/Test Split: 80/20 (random_state=42)

## Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd BioInformatics
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set up Kaggle API**:
   - Download `kaggle.json` from https://www.kaggle.com/settings → API → Create New Token
   - Place it in `~/.kaggle/kaggle.json`
   - Set permissions: `chmod 600 ~/.kaggle/kaggle.json`

## Usage

### Training the Model

Run the training script to download the dataset, extract features, train the model, and save it:

```bash
python train.py
```

The trained model will be saved to `models/affinity_model.pt`.

### Making Predictions

Use the inference script to predict binding affinity for new protein-ligand pairs:

```bash
python load_model.py --protein_seq "MKTAYIAKQRQISFVKSHFSRQ" --ligand_smiles "CCO"
```

Or use as a Python module:

```python
from load_model import AffinityPredictor

predictor = AffinityPredictor(model_path="models/affinity_model.pt")
affinity = predictor.predict(
    protein_seq="MKTAYIAKQRQISFVKSHFSRQ",
    ligand_smiles="CCO"
)
print(f"Predicted affinity: {affinity:.4f}")
```

## Project Structure

```
BioInformatics/
├── data_loader.py          # Dataset download and loading
├── feature_engineering.py  # Protein and ligand feature extraction
├── model.py                # PyTorch MLP model definition
├── train.py                # Training pipeline
├── evaluate.py             # Evaluation metrics
├── load_model.py           # Inference script
├── requirements.txt        # Python dependencies
├── README.md               # This file
└── models/                 # Saved models (created after training)
    └── affinity_model.pt
```

## Model Pipeline

1. **Data Loading**: Download and load dataset from Kaggle
2. **Preprocessing**: Remove missing values, validate columns
3. **Feature Extraction**: 
   - Extract protein amino acid composition
   - Extract ligand Morgan fingerprints
   - Fuse features into single vector
4. **Data Splitting**: 80% training, 20% testing
5. **Model Training**: Train MLP for 200 epochs
6. **Evaluation**: Calculate MSE, RMSE, MAE on test set
7. **Model Saving**: Save trained model weights
8. **Inference**: Load model and make predictions

## Evaluation Metrics

The model is evaluated using:
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)

## Backend Integration

The `load_model.py` script is designed for easy integration into Flask/FastAPI backends:

```python
from load_model import AffinityPredictor

predictor = AffinityPredictor()

@app.post("/predict")
def predict_affinity(protein_seq: str, ligand_smiles: str):
    affinity = predictor.predict(protein_seq, ligand_smiles)
    return {"affinity": affinity}
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- RDKit 2023.3+
- pandas, numpy, scikit-learn
- Kaggle API

## License

This project is for research and educational purposes.

## Author

PRIEYAN

