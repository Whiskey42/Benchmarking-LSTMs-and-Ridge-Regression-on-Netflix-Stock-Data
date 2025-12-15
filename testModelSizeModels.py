import matplotlib as mpl
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import tensorflow as tf
import numpy as np
import os

from Dataloader2 import Data 



def createHeatMap(filename, rmse_matrix, xTicks, yTicks):
    mpl.rcParams.update({
        "font.family": "serif",    # match LaTeX document
        "font.size": 10,           # document font size
        "axes.labelsize": 10,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    COLUMNWIDTH_PT = 246.0           # LaTeX \columnwidth
    INCHES_PER_PT = 1/72.27
    FIG_WIDTH = COLUMNWIDTH_PT * INCHES_PER_PT
    FIG_HEIGHT = FIG_WIDTH * 0.6      # adjust aspect ratio
    STANDARD_LINEWIDTH = 1.5

    fig, axes = plt.subplots(1, 1, figsize=(FIG_WIDTH, 1.3*FIG_HEIGHT))

    axes.imshow(rmse_matrix)

    # MSE plot
    im0 = axes.imshow(rmse_matrix, aspect='auto', cmap='viridis', origin='lower')
    axes.set_xticks(np.arange(len(xTicks)))
    axes.set_xticklabels(xTicks, rotation=45, ha='right')
    axes.set_yticks(np.arange(len(yTicks)))
    axes.set_yticklabels(yTicks)
    axes.set_ylabel("Activation func. layer 1  ")
    axes.set_xlabel("Activation func. layer 2  ")


    # Add values inside each cell
    for i in range(rmse_matrix.shape[0]):
        for j in range(rmse_matrix.shape[1]):
            axes.text(j, i, f"{rmse_matrix[i, j]:.3f}",
                      ha='center', va='center',
                      color='black' if rmse_matrix[i, j] >0.95 else 'white',
                      fontsize=8)

    # Colorbar
    cbar0 = fig.colorbar(im0, ax=axes, fraction=0.046, pad=0.04)
    ticks = np.linspace(rmse_matrix.min(), rmse_matrix.max(), num=4)
    cbar0.set_ticks(ticks)
    cbar0.set_ticklabels([f"{t:.3f}" for t in ticks]) 

    plt.tight_layout()
    #fig.savefig(filename+".pdf", dpi=300, bbox_inches='tight', format='pdf')
    plt.show()
    plt.close(fig)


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
    return np.sqrt(mean_squared_error(y_true_step, y_pred_step))


def read_path(filename):
    if not filename.endswith(".keras"):
        print("Error")

    try:
        size_part, config_part = filename.split("_model_")
    except ValueError:
        print("Error") # Skip files that don't match the naming convention

    #Check if the seq_length and prediction_length what is expected
    if config_part != f"{seq_length}_{prediction_length}.keras":
        print("Error")

    layers = [int(x) for x in size_part.split("_")]
    return layers
       
        


# --- Configuration ---
np.random.seed(1)
tf.random.set_seed(1)

target_lstm_layers = [[25], [50], [100], [25, 25], [50, 50]] 
target_dense_sizes = [25, 50]
seq_length = 20        # Look back 20 days
prediction_length = 5  # Predict next 5 days

d = Data(seq_length, prediction_length, False)
d.loadCSV("data/netflix.csv")
d.pickXYcolumn("Date", "Close/Last") 
d.train_test_val_split(0.2, 0.1)

lstmUnitSizes = [[25], [50], [100], [25, 25], [50, 50]]
denseHiddenSizes = [25, 50]

rmse_matrix = np.full((len(lstmUnitSizes), len(denseHiddenSizes)), np.nan)

model_dir = "models/test_model_size"

# Load a model
for filename in os.listdir(model_dir):
    model = tf.keras.models.load_model(os.path.join(model_dir, filename))    

    preds = model.predict(d.x_test)

    # Add the model to the correspoding place in the matrix
    params = read_path(filename)
    yindex = denseHiddenSizes.index(params[-1]) # Last element is dense size
    xindex = lstmUnitSizes.index(params[:-1])   # All the rest are LSTM sizes
    rmse_matrix[xindex, yindex] = evaluate_performance(d.y_test, preds, step_index=4)

# Define the xticks
xticks = []
for unitSize in lstmUnitSizes:
    temp = f"{unitSize[0]}"
    for size in unitSize[1:]:
        temp += f"_{size}"
    xticks.append(temp)

createHeatMap("file", rmse_matrix, denseHiddenSizes, xticks)

baseline_rmse = np.sqrt(mean_squared_error(d.y_test[1:], d.y_test[:-1])) 
print("The baseline RMSE is: ", baseline_rmse)
