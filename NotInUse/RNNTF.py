import tensorflow as tf
import numpy as np
from Dataloader import Data

np.random.seed(1)
tf.random.set_seed(1)

seq_length = 20
prediction_length = 2


# Notes on the data 
# The data at 0 is the cronologically last datapoint 
# So x_test[-1] is right after x_train[0] 


d = Data(seq_length, prediction_length)
d.loadCSV("data/netflix.csv")
d.pickXYcolumn("Date", "Close/Last")
d.train_test_val_split(0.2, 0.1)
d.plot("path", "Date", "Value")

model = tf.keras.Sequential([
    tf.keras.layers.SimpleRNN(64, input_shape=(seq_length, 1)),
    tf.keras.layers.Dense(prediction_length)
])

model.compile(optimizer='adam', loss='mse')
model.summary()

history = model.fit(
    d.x_train, d.y_train,
    epochs=10,
    batch_size=32,
    validation_data=(d.x_test, d.y_test),
    verbose=1
)

# Make predictions

predictions = []

xdata = d.x_train[0].reshape(1, seq_length, 1)

for i in range(1):
    pred = model.predict(xdata, verbose=0)
    predictions.append(pred[0][0])

    xdata = np.roll(xdata, -1, axis=1)
    xdata[0, -1, 0] = pred[0][0]


preds = np.array(predictions).flatten().reshape(-1, 1)

d.plotPrediction("", "Date", "Value", preds)
