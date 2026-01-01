"""
Data Loader Module
Downloads and loads the PDBBind Protein-Ligand Binding Affinity Dataset from Kaggle.
Also supports loading from local PDB dataset structure.
"""

import os
import pandas as pd
import subprocess
from pathlib import Path
from Bio import PDB
from rdkit import Chem
import warnings
warnings.filterwarnings('ignore')


def download_kaggle_dataset(dataset_name: str, output_dir: str = "data") -> str:
    """
    Download dataset from Kaggle using Kaggle API.
    
    Args:
        dataset_name: Kaggle dataset identifier (e.g., 'madukacharles/pdbbind-protein-ligand-binding-affinity-dataset')
        output_dir: Directory to save the downloaded dataset
        
    Returns:
        Path to the downloaded dataset directory
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Check if Kaggle API credentials are set
    kaggle_dir = Path.home() / ".kaggle"
    if not (kaggle_dir / "kaggle.json").exists():
        raise FileNotFoundError(
            "Kaggle API credentials not found. Please place kaggle.json in ~/.kaggle/ directory. "
            "Download it from https://www.kaggle.com/settings -> API -> Create New Token"
        )
    
    print(f"Downloading dataset: {dataset_name}")
    print(f"Output directory: {output_dir}")
    
    # Download dataset using Kaggle CLI
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_name, "-p", output_dir, "--unzip"],
            check=True,
            capture_output=True,
            text=True
        )
        print(f"Dataset downloaded successfully to {output_dir}")
    except subprocess.CalledProcessError as e:
        print(f"Error downloading dataset: {e.stderr}")
        raise
    except FileNotFoundError:
        raise FileNotFoundError(
            "Kaggle CLI not found. Install it using: pip install kaggle"
        )
    
    return output_dir


def find_csv_file(directory: str) -> str:
    """
    Find the first CSV file in the given directory.
    
    Args:
        directory: Directory to search for CSV files
        
    Returns:
        Path to the CSV file
    """
    csv_files = list(Path(directory).glob("*.csv"))
    
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {directory}")
    
    if len(csv_files) > 1:
        print(f"Multiple CSV files found. Using: {csv_files[0]}")
    
    return str(csv_files[0])


def extract_protein_sequence_from_pdb(pdb_path: str) -> str:
    """
    Extract amino acid sequence from PDB file.
    
    Args:
        pdb_path: Path to PDB file
        
    Returns:
        Amino acid sequence string
    """
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure('protein', pdb_path)

    def _three_to_one(resname: str) -> str:
        """Robust conversion from 3-letter residue name to 1-letter code.
        Tries to use Bio.PDB.Polypeptide.three_to_one if available, otherwise
        falls back to Bio.Data.IUPACData.protein_letters_3to1 mapping with
        sensible uppercase handling and a few common special cases.
        """
        # Try Biopython's Polypeptide conversion if present
        try:
            from Bio.PDB.Polypeptide import three_to_one as _t2o
            return _t2o(resname)
        except Exception:
            pass

        # Fallback to IUPAC mapping
        try:
            from Bio.Data import IUPACData
            mapping = {k.upper(): v for k, v in IUPACData.protein_letters_3to1.items()}
            res = resname.strip().upper()
            if res in mapping:
                return mapping[res]

            # Common special cases
            if res == 'MSE':
                return 'M'
        except Exception:
            pass

        return None

    sequence = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if PDB.is_aa(residue):
                    resname = residue.get_resname()
                    aa_code = _three_to_one(resname)
                    if aa_code:
                        sequence.append(aa_code)

    return ''.join(sequence)


def extract_smiles_from_ligand_file(ligand_path: str) -> str:
    """
    Extract SMILES string from ligand file (SDF or MOL2).
    
    Args:
        ligand_path: Path to ligand file (.sdf or .mol2)
        
    Returns:
        SMILES string
    """
    try:
        if ligand_path.endswith('.sdf'):
            mol = Chem.MolFromMolFile(ligand_path)
        elif ligand_path.endswith('.mol2'):
            mol = Chem.MolFromMol2File(ligand_path)
        else:
            return None
        
        if mol is None:
            return None
        
        return Chem.MolToSmiles(mol)
    except Exception as e:
        print(f"Warning: Could not extract SMILES from {ligand_path}: {e}")
        return None


def process_pdbbind_dataset(dataset_dir: str, csv_path: str) -> pd.DataFrame:
    """
    Process PDBBind dataset from local directory structure.
    
    Args:
        dataset_dir: Directory containing PDB ID subdirectories
        csv_path: Path to CSV file with pdb_id and label columns
        
    Returns:
        DataFrame with columns: protein_seq, ligand_smiles, affinity
    """
    print(f"Processing PDBBind dataset from: {dataset_dir}")
    
    # Load CSV with PDB IDs and affinities
    df_labels = pd.read_csv(csv_path)
    print(f"Found {len(df_labels)} entries in CSV")
    
    # Rename label to affinity
    if 'label' in df_labels.columns:
        df_labels = df_labels.rename(columns={'label': 'affinity'})
    
    results = []
    
    for idx, row in df_labels.iterrows():
        pdb_id = row['pdb_id'].lower()
        affinity = row['affinity']
        
        pdb_dir = Path(dataset_dir) / pdb_id
        
        if not pdb_dir.exists():
            print(f"Warning: Directory not found for {pdb_id}, skipping...")
            continue
        
        # Find protein PDB file
        protein_pdb = pdb_dir / f"{pdb_id}_protein.pdb"
        if not protein_pdb.exists():
            # Try alternative naming
            protein_pdb = pdb_dir / f"{pdb_id}_complex.pdb"
        
        # Find ligand file
        ligand_sdf = pdb_dir / f"{pdb_id}_ligand.sdf"
        ligand_mol2 = pdb_dir / f"{pdb_id}_ligand.mol2"
        
        ligand_path = None
        if ligand_sdf.exists():
            ligand_path = ligand_sdf
        elif ligand_mol2.exists():
            ligand_path = ligand_mol2
        
        if not protein_pdb.exists() or ligand_path is None:
            print(f"Warning: Missing files for {pdb_id}, skipping...")
            continue
        
        # Extract protein sequence
        try:
            protein_seq = extract_protein_sequence_from_pdb(str(protein_pdb))
            if not protein_seq:
                print(f"Warning: Could not extract sequence from {pdb_id}, skipping...")
                continue
        except Exception as e:
            print(f"Warning: Error extracting sequence from {pdb_id}: {e}, skipping...")
            continue
        
        # Extract SMILES
        ligand_smiles = extract_smiles_from_ligand_file(str(ligand_path))
        if not ligand_smiles:
            print(f"Warning: Could not extract SMILES from {pdb_id}, skipping...")
            continue
        
        results.append({
            'protein_seq': protein_seq,
            'ligand_smiles': ligand_smiles,
            'affinity': affinity
        })
        
        if (idx + 1) % 50 == 0:
            print(f"Processed {idx + 1}/{len(df_labels)} entries...")
    
    df = pd.DataFrame(results)
    if df.empty:
        raise ValueError(
            "No protein-ligand pairs were processed. This usually indicates that sequence or SMILES extraction failed. "
            "Check that PDB/ligand files exist and that Biopython/rdkit are installed and compatible."
        )
    print(f"\nSuccessfully processed {len(df)} protein-ligand pairs")
    return df


def load_dataset(csv_path: str = None, dataset_name: str = None, data_dir: str = "data", dataset_dir: str = None) -> pd.DataFrame:
    """
    Load the PDBBind dataset from CSV file or local PDB structure.
    
    Args:
        csv_path: Direct path to CSV file (if None, will download from Kaggle or use local)
        dataset_name: Kaggle dataset identifier (required if csv_path is None and no local dataset)
        data_dir: Directory to save/load dataset (for Kaggle downloads)
        dataset_dir: Directory containing PDB ID subdirectories (for local PDB dataset)
        
    Returns:
        DataFrame with columns: protein_seq, ligand_smiles, affinity
    """
    # Check if we have a local PDB dataset structure
    if dataset_dir is None:
        # Check common locations
        if Path("dataset").exists() and Path("dataset/pdbbind_v2013_core.csv").exists():
            dataset_dir = "dataset"
            csv_path = "dataset/pdbbind_v2013_core.csv"
            print(f"Found local PDB dataset at: {dataset_dir}")
    
    # If we have a local PDB dataset structure, process it
    if dataset_dir and Path(dataset_dir).exists():
        csv_file = csv_path or Path(dataset_dir) / "pdbbind_v2013_core.csv"
        if Path(csv_file).exists():
            df = process_pdbbind_dataset(dataset_dir, csv_file)
        else:
            # Look for any CSV in dataset directory
            csv_files = list(Path(dataset_dir).glob("*.csv"))
            if csv_files:
                df = process_pdbbind_dataset(dataset_dir, str(csv_files[0]))
            else:
                raise FileNotFoundError(f"No CSV file found in {dataset_dir}")
    # If CSV path is provided and it's a processed CSV, use it directly
    elif csv_path and os.path.exists(csv_path):
        print(f"Loading dataset from: {csv_path}")
        df = pd.read_csv(csv_path)
        
        # Check if this is a processed CSV or needs processing
        if 'protein_seq' in df.columns and 'ligand_smiles' in df.columns:
            # Already processed
            pass
        elif 'pdb_id' in df.columns:
            # Need to process - but we don't have dataset_dir
            raise ValueError(
                "CSV contains pdb_id but no dataset directory provided. "
                "Please provide dataset_dir parameter or use a processed CSV."
            )
    else:
        # Download from Kaggle if not already present
        if dataset_name is None:
            dataset_name = "madukacharles/pdbbind-protein-ligand-binding-affinity-dataset"
        
        # Check if dataset already exists
        csv_files = list(Path(data_dir).glob("*.csv"))
        if csv_files:
            csv_path = str(csv_files[0])
            print(f"Using existing dataset: {csv_path}")
        else:
            # Download dataset
            download_kaggle_dataset(dataset_name, data_dir)
            csv_path = find_csv_file(data_dir)
        
        df = pd.read_csv(csv_path)
    
    # Validate required columns
    required_columns = ["protein_seq", "ligand_smiles", "affinity"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        raise ValueError(
            f"Dataset missing required columns: {missing_columns}. "
            f"Available columns: {list(df.columns)}"
        )
    
    # Remove rows with missing values
    initial_rows = len(df)
    df = df.dropna(subset=required_columns)
    removed_rows = initial_rows - len(df)
    
    if removed_rows > 0:
        print(f"Removed {removed_rows} rows with missing values")
    
    print(f"Dataset loaded: {len(df)} samples")
    print(f"Columns: {list(df.columns)}")
    
    return df


if __name__ == "__main__":
    # Test data loading - will automatically detect local dataset if available
    df = load_dataset()
    print("\nDataset preview:")
    print(df.head())
    print(f"\nDataset shape: {df.shape}")
    print(f"\nAffinity statistics:")
    print(df["affinity"].describe())

