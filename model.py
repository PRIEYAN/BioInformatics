"""
Deep Learning Model Module
Defines the Multilayer Perceptron (MLP) regression model for binding affinity prediction.
"""

import torch
import torch.nn as nn


class BindingAffinityModel(nn.Module):
    """
    Multilayer Perceptron for Protein-Ligand Binding Affinity Prediction.
    
    Architecture:
    - Input: 2068 features (20 protein + 2048 ligand)
    - Dense 256 → ReLU
    - Dense 128 → ReLU
    - Output 1 → Linear (regression)
    """
    
    def __init__(self, input_dim: int = 2068, hidden_dim1: int = 256, hidden_dim2: int = 128):
        """
        Initialize the model.
        
        Args:
            input_dim: Input feature dimension (default: 2068)
            hidden_dim1: First hidden layer dimension (default: 256)
            hidden_dim2: Second hidden layer dimension (default: 128)
        """
        super(BindingAffinityModel, self).__init__()
        
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dim2, 1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, 1) with predicted binding affinity
        """
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x


def create_model(input_dim: int = 2068) -> BindingAffinityModel:
    """
    Factory function to create a new model instance.
    
    Args:
        input_dim: Input feature dimension
        
    Returns:
        Initialized BindingAffinityModel
    """
    model = BindingAffinityModel(input_dim=input_dim)
    return model


if __name__ == "__main__":
    # Test model creation and forward pass
    print("Testing model architecture...")
    model = create_model()
    
    # Print model architecture
    print(model)
    
    # Test forward pass
    batch_size = 4
    test_input = torch.randn(batch_size, 2068)
    output = model(test_input)
    
    print(f"\nInput shape: {test_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Sample output: {output[0].item():.4f}")

