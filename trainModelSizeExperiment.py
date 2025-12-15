import tensorflow as tf
from keras.layers import LSTM, Dense, Dropout
import numpy as np

from Dataloader2 import Data 

# --- Configuration ---
np.random.seed(1)
tf.random.set_seed(1)

useDiffs = False

seq_length = 20        # Look back 20 days
prediction_length = 5  # Predict next 1 days

# --- 1. Load and Prepare Data ---
d = Data(seq_length, prediction_length, useDiffs)
d.loadCSV("data/netflix.csv")
d.pickXYcolumn("Date", "Close/Last") 
d.train_test_val_split(0.2, 0.1)
#d.plot("path", "Date", "Value")

lstmUnitSizes = [[25], [50], [100], [25, 25], [50, 50]]
denseHiddenSizes = [25, 50]

for unitSize in lstmUnitSizes:
    for denseHidden in denseHiddenSizes:
        model = tf.keras.Sequential()
        
        num_lstm_layers = len(unitSize)
        
        for i, units in enumerate(unitSize):
            # Determine if this is the last LSTM layer
            is_last_lstm = (i == num_lstm_layers - 1)
            ret_seq = not is_last_lstm 
            
            # Input shape is only needed for the first layer
            if i == 0:
                model.add(LSTM(units=units, return_sequences=ret_seq, input_shape=(seq_length, 1)))
            else:
                model.add(LSTM(units=units, return_sequences=ret_seq))
                
            model.add(Dropout(0.2))
        
        model.add(Dense(units=denseHidden, activation='relu')) 
        model.add(Dense(units=prediction_length)) 

        model.compile(optimizer="adam", loss="mse")

        history = model.fit(
            d.x_train, d.y_train,
            epochs=100,
            batch_size=32,
            validation_data=(d.x_val, d.y_val),
            verbose=1
        )

        savepath = "models/test_model_size/"
        for size in unitSize:
            savepath += f"{size}_"
        savepath += f"{denseHidden}_model_{seq_length}_{prediction_length}.keras"
        model.save(savepath)

        print("Model saved to: ", savepath)

        