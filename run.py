"""
Interactive Prediction Runner
Takes input() from user and predicts binding affinity.
"""

import torch
import os
from load_model import AffinityPredictor


def main():

    print("\n=======================================")
    print(" Protein–Ligand Binding Affinity Tool")
    print("=======================================\n")

    model_path = "models/affinity_model.pt"

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using train.py")
        return

    # Load model
    predictor = AffinityPredictor(model_path=model_path)

    while True:
        print("\nEnter Input Values\n")

        protein_seq = input("Enter Protein Sequence: ").strip()
        ligand_smiles = input("Enter Ligand SMILES: ").strip()

        if not protein_seq or not ligand_smiles:
            print("Invalid input — both fields are required.")
            continue

        print("\nPredicting...\n")

        affinity = predictor.predict(protein_seq, ligand_smiles)

        print("=======================================")
        print(f" Predicted Binding Affinity : {affinity:.4f}")
        print("=======================================\n")

        again = input("Run again? (y/n): ").lower()

        if again != "y":
            print("\nExiting\n")
            break


if __name__ == "__main__":
    main()
