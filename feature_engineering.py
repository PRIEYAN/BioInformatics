"""
Feature Engineering Module
Extracts features from protein sequences and ligand SMILES strings.
"""

import numpy as np
from typing import List, Tuple
from rdkit import Chem
from rdkit.Chem import AllChem


# Standard 20 amino acids
AMINO_ACIDS = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 
               'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y']


def extract_protein_features(protein_seq: str) -> np.ndarray:
    """
    Extract Amino Acid Composition Vector (20D) from protein sequence.
    
    Computes normalized frequency of each of the 20 standard amino acids.
    
    Args:
        protein_seq: Amino acid sequence string
        
    Returns:
        numpy array of shape (20,) with normalized frequencies
    """
    # Convert to uppercase and filter valid amino acids
    seq_upper = protein_seq.upper()
    valid_seq = ''.join([aa for aa in seq_upper if aa in AMINO_ACIDS])
    
    if len(valid_seq) == 0:
        # Return zero vector if no valid amino acids
        return np.zeros(20, dtype=np.float32)
    
    # Count occurrences of each amino acid
    composition = np.zeros(20, dtype=np.float32)
    for i, aa in enumerate(AMINO_ACIDS):
        composition[i] = valid_seq.count(aa)
    
    # Normalize by sequence length to get frequencies
    composition = composition / len(valid_seq)
    
    return composition


def extract_ligand_features(ligand_smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """
    Extract RDKit Morgan Fingerprint from SMILES string.
    
    Args:
        ligand_smiles: SMILES string representation of the ligand
        radius: Radius for Morgan fingerprint (default: 2)
        n_bits: Number of bits in fingerprint (default: 2048)
        
    Returns:
        numpy array of shape (n_bits,) with fingerprint bits
    """
    try:
        # Parse SMILES string to RDKit molecule
        mol = Chem.MolFromSmiles(ligand_smiles)
        
        if mol is None:
            # Invalid SMILES, return zero vector
            print(f"Warning: Invalid SMILES string: {ligand_smiles}")
            return np.zeros(n_bits, dtype=np.float32)
        
        # Generate Morgan fingerprint
        fingerprint = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        
        # Convert RDKit BitVector to numpy array
        fingerprint_array = np.zeros(n_bits, dtype=np.float32)
        for idx in fingerprint.GetOnBits():
            fingerprint_array[idx] = 1.0
        
        return fingerprint_array
        
    except Exception as e:
        print(f"Error processing SMILES {ligand_smiles}: {e}")
        return np.zeros(n_bits, dtype=np.float32)


def fuse_features(protein_features: np.ndarray, ligand_features: np.ndarray) -> np.ndarray:
    """
    Concatenate protein and ligand features into a single feature vector.
    
    Args:
        protein_features: Protein feature vector (20D)
        ligand_features: Ligand feature vector (2048D)
        
    Returns:
        Fused feature vector (2068D)
    """
    return np.concatenate([protein_features, ligand_features])


def extract_features_batch(protein_seqs: List[str], ligand_smiles_list: List[str]) -> np.ndarray:
    """
    Extract features for a batch of protein-ligand pairs.
    
    Args:
        protein_seqs: List of protein sequences
        ligand_smiles_list: List of SMILES strings
        
    Returns:
        numpy array of shape (n_samples, 2068) with fused features
    """
    features_list = []
    
    for protein_seq, ligand_smiles in zip(protein_seqs, ligand_smiles_list):
        # Extract individual features
        protein_feat = extract_protein_features(protein_seq)
        ligand_feat = extract_ligand_features(ligand_smiles)
        
        # Fuse features
        fused_feat = fuse_features(protein_feat, ligand_feat)
        features_list.append(fused_feat)
    
    return np.array(features_list, dtype=np.float32)


if __name__ == "__main__":
    # Test feature extraction
    test_protein = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"
    test_smiles = "CCO"
    
    print("Testing feature extraction...")
    protein_feat = extract_protein_features(test_protein)
    ligand_feat = extract_ligand_features(test_smiles)
    fused_feat = fuse_features(protein_feat, ligand_feat)
    
    print(f"Protein features shape: {protein_feat.shape}")
    print(f"Ligand features shape: {ligand_feat.shape}")
    print(f"Fused features shape: {fused_feat.shape}")
    print(f"Protein features sum (should be ~1.0): {protein_feat.sum():.4f}")
    print(f"Ligand features sum: {ligand_feat.sum()}")

