import numpy as np

def run_free_simulation(model, d, steps=100):
    """
    Runs a Closed-Loop (Free Run) simulation and uses the Data class to plot it.
    """
    print(f"--- Starting Free Run Simulation ({steps} days) ---")
    
    # 1. Start with the very first window of the test set
    current_window = d.x_test[0].reshape(1, d.seq_length, 1)
    
    simulated_data = []
    
    # Calculate iterations needed (since we predict 'future_pred' steps at a time)
    iterations = int(np.ceil(steps / d.future_pred))
    
    for i in range(iterations):
        preds = model.predict(current_window, verbose=0)
        
        # Add to results
        new_preds = preds.flatten()
        simulated_data.extend(new_preds)
        
        # Update window for next loop (Drop oldest k, add new k)
        new_preds_reshaped = new_preds.reshape(1, d.future_pred, 1)
        kept_history = current_window[:, d.future_pred:, :]
        current_window = np.concatenate((kept_history, new_preds_reshaped), axis=1)

    # Trim to exact length requested
    simulated_data = np.array(simulated_data[:steps])
    
    # --- CALL YOUR PLOTTING FUNCTION ---
    # We set specific_step=0.
    # Why? The simulation generates a continuous line starting at t+1.
    # d.y_test[:, 0] contains the actual values for t+1, t+2... (continuous).
    # If we used the default (step 4), the actuals would be shifted by 5 days.
    d.plotPrediction2(
        savepath="free_run.png", 
        xlabel="Date", 
        ylabel="Price Change", 
        y_test_pred=simulated_data, 
        testVal="test",
        specific_step=0 
    )

# --- How to call it ---
# run_free_simulation(model, d, steps=150)