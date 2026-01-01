"""
Evaluation Module
Provides functions for evaluating model performance with various metrics.
"""

import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculate evaluation metrics for regression.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        
    Returns:
        Dictionary containing MSE, RMSE, and MAE
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    
    return {
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae
    }


def evaluate_model(model: torch.nn.Module, data_loader: torch.utils.data.DataLoader, device: str = None) -> dict:
    """
    Evaluate model on a dataset.
    
    Args:
        model: Trained PyTorch model
        data_loader: DataLoader for evaluation data
        device: Device to run evaluation on
        
    Returns:
        Dictionary containing evaluation metrics
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.eval()
    predictions = []
    labels = []
    
    with torch.no_grad():
        for features, target_labels in data_loader:
            features = features.to(device)
            outputs = model(features)
            predictions.extend(outputs.cpu().numpy().flatten())
            labels.extend(target_labels.numpy())
    
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    metrics = calculate_metrics(labels, predictions)
    return metrics


def print_metrics(metrics: dict, dataset_name: str = "Dataset"):
    """
    Print evaluation metrics in a formatted way.
    
    Args:
        metrics: Dictionary containing metrics
        dataset_name: Name of the dataset being evaluated
    """
    print(f"\n{dataset_name} Metrics:")
    print(f"  MSE:  {metrics['MSE']:.4f}")
    print(f"  RMSE: {metrics['RMSE']:.4f}")
    print(f"  MAE:  {metrics['MAE']:.4f}")


if __name__ == "__main__":
    # Example usage
    print("Evaluation module loaded successfully.")
    print("Use evaluate_model() to evaluate a trained model on a dataset.")

