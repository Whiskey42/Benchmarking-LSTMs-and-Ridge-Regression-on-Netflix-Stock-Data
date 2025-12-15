import tensorflow as tf
from keras.layers import LSTM, Dense, Dropout
import numpy as np

from metrics import evaluate_performance, evaluate_diff_performance
from freeRunModel import run_free_simulation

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
d.plot("path", "Date", "Value")

# --- 2. Build Model ---
model = tf.keras.Sequential([
    # Input Shape: (20 steps, 1 feature)
    LSTM(units=50, return_sequences=True, input_shape=(seq_length, 1)),  
    Dropout(0.2),  
    LSTM(units=50, return_sequences=False),  
    Dropout(0.2),  
    Dense(units=25),  
    
    # CRITICAL CHANGE: Output layer must match prediction_length (5)
    Dense(units=prediction_length) 
])

model.compile(
    optimizer="adam", 
    loss="mse"
)

model.summary()

# --- 3. Train ---
history = model.fit(
    d.x_train, d.y_train,
    epochs=10,
    batch_size=32,
    validation_data=(d.x_val, d.y_val),
    verbose=1
)

model.save('models/50_50_25_model_20_5.keras')


# Make predictions on Test Data
print("\nGenerating predictions...")
preds = model.predict(d.x_test)

#run_free_simulation(model, d, steps=150)

if not useDiffs:
    evaluate_performance(d.y_test, preds, step_index=4)
else:
    evaluate_diff_performance(d.y_test, preds, step_index=4)

d.plotPrediction2("prediction_plot.png", "Date", "Price Change ($)", preds, testVal="test")