import numpy as np
import tensorflow as tf

from Dataloader2 import Data
from testWindowSizeModels import read_path 

def run_free_simulation(model, d, steps=100):
    """
    Runs a Closed-Loop (Free Run) simulation and plots it using validation data
    """
    
    current_window = d.x_val[0].reshape(1, d.seq_length, 1)
    
    simulated_data = []
    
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
    
    d.plotPrediction2(
        savepath="free_run.png", 
        xlabel="Date", 
        ylabel="Price ($)", 
        y_test_pred=simulated_data, 
        testVal="val",
        specific_step=0 
    )


filename = ""

model = tf.keras.models.load_model("models/test_window_size/" + filename)   

params = read_path(filename)

d = Data(params[0], params[1], False)
d.loadCSV("data/netflix.csv")
d.pickXYcolumn("Date", "Close/Last") 
d.train_test_val_split(0.2, 0.1)  

run_free_simulation(model, d, steps=150)