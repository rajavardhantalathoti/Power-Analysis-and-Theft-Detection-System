
import numpy as np

def ensemble_predict(models, X):
    """
    Weighted average of predictions from multiple models.
    models: List of tuples (model, weight)
    """
    final_pred = np.zeros((X.shape[0], 1))
    total_weight = 0
    
    for model, weight in models:
        pred = model.predict(X)
        final_pred += pred * weight
        total_weight += weight
        
    return final_pred / total_weight
