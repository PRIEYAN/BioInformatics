"""
Training Module
Main training script for the Protein-Ligand Binding Affinity prediction model.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import os

from data_loader import load_dataset
from feature_engineering import extract_features_batch
from model import create_model


class AffinityDataset(Dataset):
    """
    PyTorch Dataset for binding affinity data.
    """
    
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        """
        Initialize dataset.
        
        Args:
            features: Feature array of shape (n_samples, 2068)
            labels: Label array of shape (n_samples,)
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    num_epochs: int = 200,
    learning_rate: float = 1e-3,
    device: str = None
) -> nn.Module:
    """
    Train the binding affinity prediction model.
    
    Args:
        model: PyTorch model to train
        train_loader: DataLoader for training data
        num_epochs: Number of training epochs (default: 200)
        learning_rate: Learning rate for Adam optimizer (default: 1e-3)
        device: Device to train on ('cuda' or 'cpu')
        
    Returns:
        Trained model
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = model.to(device)
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print(f"Training on device: {device}")
    print(f"Number of epochs: {num_epochs}")
    print(f"Learning rate: {learning_rate}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print("\nStarting training...\n")
    
    # Training loop
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        num_batches = 0
        
        # Progress bar for each epoch
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for features, labels in pbar:
            # Move to device
            features = features.to(device)
            labels = labels.to(device).unsqueeze(1)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / num_batches
        
        # Print loss every 10 epochs
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Average Loss: {avg_loss:.4f}")
    
    print("\nTraining completed!")
    return model


def main():
    """
    Main training pipeline.
    """
    print("=" * 60)
    print("Protein-Ligand Binding Affinity Prediction - Training")
    print("=" * 60)
    
    # Step 1: Load dataset
    print("\n[Step 1] Loading dataset...")
    df = load_dataset()
    
    # Step 2: Extract features
    print("\n[Step 2] Extracting features...")
    print("This may take a while for large datasets...")
    
    protein_seqs = df["protein_seq"].tolist()
    ligand_smiles = df["ligand_smiles"].tolist()
    affinities = df["affinity"].values
    
    # Extract features in batches
    features = extract_features_batch(protein_seqs, ligand_smiles)
    
    print(f"Features extracted: {features.shape}")
    print(f"Affinity range: [{affinities.min():.2f}, {affinities.max():.2f}]")
    print(f"Affinity mean: {affinities.mean():.2f}, std: {affinities.std():.2f}")
    
    # Step 3: Train-test split
    print("\n[Step 3] Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        features, affinities, test_size=0.2, random_state=42
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Step 4: Create data loaders
    print("\n[Step 4] Creating data loaders...")
    train_dataset = AffinityDataset(X_train, y_train)
    test_dataset = AffinityDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Step 5: Create model
    print("\n[Step 5] Creating model...")
    model = create_model(input_dim=features.shape[1])
    
    # Step 6: Train model
    print("\n[Step 6] Training model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trained_model = train_model(
        model=model,
        train_loader=train_loader,
        num_epochs=200,
        learning_rate=1e-3,
        device=device
    )
    
    # Step 7: Save model
    print("\n[Step 7] Saving model...")
    os.makedirs("models", exist_ok=True)
    model_path = "models/affinity_model.pt"
    torch.save(trained_model.state_dict(), model_path)
    print(f"Model saved to: {model_path}")
    
    # Step 8: Evaluate on test set
    print("\n[Step 8] Evaluating on test set...")
    trained_model.eval()
    test_predictions = []
    test_labels = []
    
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = trained_model(features)
            test_predictions.extend(outputs.cpu().numpy().flatten())
            test_labels.extend(labels.numpy())
    
    test_predictions = np.array(test_predictions)
    test_labels = np.array(test_labels)
    
    # Calculate metrics
    mse = np.mean((test_predictions - test_labels) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(test_predictions - test_labels))
    
    print(f"\nTest Set Metrics:")
    print(f"  MSE:  {mse:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE:  {mae:.4f}")
    
    print("\n" + "=" * 60)
    print("Training pipeline completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

