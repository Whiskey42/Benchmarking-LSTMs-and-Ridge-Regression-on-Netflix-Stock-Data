import tensorflow as tf
from keras.layers import LSTM, Dense, Dropout
import numpy as np

from Dataloader2 import Data 

# --- Configuration ---
np.random.seed(1)
tf.random.set_seed(1)

useDiffs = False

prediction_length = 5  # Predict next 1 days


window_sizes = [20, 60, 100, 140, 180]
prediction_lengths = [5, 20, 35, 50]


for seq_length in window_sizes:
    for prediction_length in prediction_lengths:
        d = Data(seq_length, prediction_length, useDiffs)
        d.loadCSV("data/netflix.csv")
        d.pickXYcolumn("Date", "Close/Last") 
        d.train_test_val_split(0.2, 0.1)

        # The best model from the test_model_size is used
        model = tf.keras.Sequential([
            LSTM(units=50, return_sequences=False, input_shape=(seq_length, 1)),  
            Dropout(0.2),
            Dense(units=25),    
            Dense(units=prediction_length) 
        ])

        model.compile(optimizer="adam", loss="mse")

        history = model.fit(
            d.x_train, d.y_train,
            epochs=100,
            batch_size=32,
            validation_data=(d.x_val, d.y_val),
            verbose=1
        )

        savepath = "models/test_window_size/"
        savepath += f"50_50_20_model"
        savepath += f"model_{seq_length}_{prediction_length}.keras"
        model.save(savepath)

        print("Model saved to: ", savepath)

        