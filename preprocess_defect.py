"""
Software Defect Preprocessing
Handles feature preparation for defect prediction models
"""

import numpy as np
import pandas as pd


def preprocess_defect_features(metrics_dict):
    """
    Preprocess software metrics for defect prediction
    
    Args:
        metrics_dict: Dictionary containing software metrics
        
    Returns:
        numpy array of shape (1, 12) containing processed features
    """
    # Expected feature order (must match training data)
    feature_order = [
        'loc',
        'cyclomatic',
        'essential',
        'design',
        'num_operands',
        'num_operators',
        'halstead_content',
        'halstead_difficulty',
        'halstead_effort',
        'halstead_error',
        'halstead_prog_time',
        'halstead_volume'
    ]
    
    # Extract features in correct order
    features = []
    for feature_name in feature_order:
        value = metrics_dict.get(feature_name, 0.0)
        features.append(float(value))
    
    # Convert to numpy array
    features_array = np.array([features])
    
    return features_array


def validate_metrics(metrics_dict):
    """
    Validate that all required metrics are present
    
    Args:
        metrics_dict: Dictionary containing software metrics
        
    Returns:
        tuple: (is_valid, error_message)
    """
    required_metrics = [
        'loc', 'cyclomatic', 'essential', 'design',
        'num_operands', 'num_operators', 'halstead_content',
        'halstead_difficulty', 'halstead_effort', 'halstead_error',
        'halstead_prog_time', 'halstead_volume'
    ]
    
    missing_metrics = [m for m in required_metrics if m not in metrics_dict]
    
    if missing_metrics:
        return False, f"Missing metrics: {', '.join(missing_metrics)}"
    
    # Check for negative values
    for key, value in metrics_dict.items():
        if value < 0:
            return False, f"Metric '{key}' cannot be negative"
    
    return True, ""


def get_defect_labels():
    """
    Get the list of defect types predicted by the model
    
    Returns:
        list: Defect type labels
    """
    return [
        "Logic Error",
        "Interface Error", 
        "Timing Error",
        "Memory Leak",
        "Null Pointer",
        "Boundary Error"
    ]
