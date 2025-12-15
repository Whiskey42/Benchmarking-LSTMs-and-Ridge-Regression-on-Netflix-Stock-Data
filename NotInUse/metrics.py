import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_performance(y_true, y_pred, step_index=0):
    """
    Evaluates specific prediction step (e.g., how well do we predict day +5?)
    """
    # If dimention > 1, extract the step_index'th prediciton
    if y_pred.ndim > 1:
        y_true_step = y_true[:, step_index]
        y_pred_step = y_pred[:, step_index]
    else:
        y_true_step = y_true
        y_pred_step = y_pred
        
    # RMSE
    rmse = np.sqrt(mean_squared_error(y_true_step, y_pred_step))
    # Naive baseline (Predicting 0 change)
    baseline_rmse = np.sqrt(mean_squared_error(y_true_step[1:], y_true_step[:-1]))

    # MAE
    mae = np.mean(np.abs(y_true_step - y_pred_step))
    # Naive baseline (Predicting 0 change)
    baseline_mae = np.mean(np.abs(y_true_step[1:] - y_true_step[:-1]))

    # Accuracy
    accuracy = 100 - mae/np.mean(y_true_step) * 100
    baseline_accuracy = 100 - baseline_mae/np.mean(y_true_step) * 100

    # R2
    r2 = r2_score(y_true_step, y_pred_step)
    baseline_r2 = r2_score(y_true_step[1:], y_true_step[:-1])
    
    print(f"--- Evaluation for Step {step_index+1} ---")
    print(f"Model RMSE:             {rmse:.4f}")
    print(f"Baseline RMSE:          {baseline_rmse:.4f}")
    print(f"Model MAE:              {mae:.4f}")
    print(f"Baseline MAE:           {baseline_mae:.4f}")
    print(f"Model accuracy:         {accuracy:.4f}%")
    print(f"Baseline accuracy:      {baseline_accuracy:.4f}%")
    print(f"R2:                     {r2:.4f}%")
    print(f"Baseline R2:            {baseline_r2:.4f}%")


def evaluate_diff_performance(y_true, y_pred, step_index=0):
    """
    Evaluates performance specifically for DIFFERENCE (Change) data.
    """
    # 1. Extract the specific step column
    if y_pred.ndim > 1:
        y_true_step = y_true[:, step_index]
        y_pred_step = y_pred[:, step_index]
    else:
        y_true_step = y_true
        y_pred_step = y_pred

    # --- 1. Directional Accuracy (The most important metric for Diffs) ---
    # Convert to +1 (Up) or -1 (Down)
    true_sign = np.sign(y_true_step)
    pred_sign = np.sign(y_pred_step)
    
    # Calculate how many signs match
    correct_direction = (true_sign == pred_sign)
    dir_acc = np.mean(correct_direction) * 100

    # --- 2. RMSE vs Zero Baseline ---
    # For diffs, the standard baseline is predicting 0 (No Change)
    rmse = np.sqrt(mean_squared_error(y_true_step, y_pred_step))
    
    zero_baseline = np.zeros_like(y_true_step)
    baseline_rmse = np.sqrt(mean_squared_error(y_true_step, zero_baseline))

    # --- 3. MAE (Mean Absolute Error) ---
    mae = mean_absolute_error(y_true_step, y_pred_step)
    baseline_mae = mean_absolute_error(y_true_step, zero_baseline)

    # --- 4. R2 Score ---
    r2 = r2_score(y_true_step, y_pred_step)

    print(f"--- Diff Model Evaluation (Step {step_index+1}) ---")
    print(f"Directional Accuracy:   {dir_acc:.2f}%  (Target: >50%)")
    print(f"Model RMSE:             {rmse:.4f}")
    print(f"Baseline (Zero) RMSE:   {baseline_rmse:.4f}")
    print(f"Model MAE:              {mae:.4f}")
    print(f"R2 Score:               {r2:.4f}")