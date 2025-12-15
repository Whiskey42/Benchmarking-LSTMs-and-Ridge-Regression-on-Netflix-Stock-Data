import numpy as np
from sklearn.metrics import mean_squared_error
import numpy as np

def evaluate_performance(y_true, y_pred, step_index=0):
    """
    Evaluates specific prediction step (e.g., how well the model predict on day +5?)
    """
    # If dimention > 1, extract the step_index'th prediciton
    if y_pred.ndim > 1:
        y_true_step = y_true[:, step_index]
        y_pred_step = y_pred[:, step_index]
    else:
        y_true_step = y_true
        y_pred_step = y_pred
        
    return np.sqrt(mean_squared_error(y_true_step, y_pred_step))


def read_path(filename):
    """
    Extracts the model size from the filename
    """
    if not filename.endswith(".keras"):
        print("Error")

    try:
        size_part, config_part = filename.split("_model_")
    except ValueError:
        print("Error") # Skip files that don't match the naming convention

    layers = [int(x) for x in size_part.split("_")]
    return layers