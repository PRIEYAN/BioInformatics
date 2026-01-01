"""
Inference Module
Loads trained model and performs binding affinity prediction for new protein-ligand pairs.
"""

import torch
import numpy as np
import sys
import os

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import create_model
from feature_engineering import extract_protein_features, extract_ligand_features, fuse_features


class AffinityPredictor:
    """
    Class for loading model and making predictions.
    """
    
    def __init__(self, model_path: str = "models/affinity_model.pt", device: str = None):
        """
        Initialize predictor with trained model.
        
        Args:
            model_path: Path to saved model weights
            device: Device to run inference on ('cuda' or 'cpu')
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.device = device
        
        # Load model
        print(f"Loading model from: {model_path}")
        self.model = create_model(input_dim=2068)
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device)
        self.model.eval()
        print("Model loaded successfully!")
    
    def predict(self, protein_seq: str, ligand_smiles: str) -> float:
        """
        Predict binding affinity for a protein-ligand pair.
        
        Args:
            protein_seq: Amino acid sequence of the protein
            ligand_smiles: SMILES string of the ligand
            
        Returns:
            Predicted binding affinity value
        """
        # Extract features
        protein_feat = extract_protein_features(protein_seq)
        ligand_feat = extract_ligand_features(ligand_smiles)
        fused_feat = fuse_features(protein_feat, ligand_feat)
        
        # Convert to tensor and add batch dimension
        features_tensor = torch.FloatTensor(fused_feat).unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            prediction = self.model(features_tensor)
            affinity = prediction.item()
        
        return affinity


def main():
    """
    Command-line interface for inference.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Predict Protein-Ligand Binding Affinity")
    parser.add_argument(
        "--model_path",
        type=str,
        default="models/affinity_model.pt",
        help="Path to trained model file"
    )
    parser.add_argument(
        "--protein_seq",
        type=str,
        required=True,
        help="Protein amino acid sequence"
    )
    parser.add_argument(
        "--ligand_smiles",
        type=str,
        required=True,
        help="Ligand SMILES string"
    )
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found at {args.model_path}")
        print("Please train the model first using train.py")
        sys.exit(1)
    
    # Initialize predictor
    predictor = AffinityPredictor(model_path=args.model_path)
    
    # Make prediction
    print("\n" + "=" * 60)
    print("Making Prediction...")
    print("=" * 60)
    print(f"Protein sequence: {args.protein_seq[:50]}...")
    print(f"Ligand SMILES: {args.ligand_smiles}")
    
    affinity = predictor.predict(args.protein_seq, args.ligand_smiles)
    
    print(f"\nPredicted Binding Affinity: {affinity:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    # If run as script, use command-line interface
    if len(sys.argv) > 1:
        main()
    else:
        # Example usage
        print("AffinityPredictor - Inference Module")
        print("\nExample usage:")
        print("  python load_model.py --protein_seq 'MKTAYIAKQRQISFVKSHFSRQ' --ligand_smiles 'CCO'")
        print("\nOr use as Python module:")
        print("  from load_model import AffinityPredictor")
        print("  predictor = AffinityPredictor()")
        print("  affinity = predictor.predict(protein_seq, ligand_smiles)")

