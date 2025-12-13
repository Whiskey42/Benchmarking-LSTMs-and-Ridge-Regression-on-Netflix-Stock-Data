import tensorflow as tf
import numpy as np
from tqdm import tqdm

from Dataloader import Data

from NN.Network import Network
from NN.Activation import Sigmoid, Softmax, LeakyReLU
from NN.Layers import Dense
from NN import Loss, Optimizers

np.random.seed(1)
tf.random.set_seed(1)

seq_length = 20
future_pred = 1

d = Data(seq_length, future_pred)
d.loadCSV("data/netflix.csv")
d.pickXYcolumn("Date", "Close/Last")
d.train_test_val_split(0.2, 0.1)
#d.plot("path", "Date", "Value")



# Define training parameters
np.random.seed(1)
initLearningRate = 0.02
epochs = 100
sample_interval = 100

# Define architecture options
layer_options = [1, 2, 3]  # Test up to 3 hidden layers
node_options = [2, 4, 8, 16]  # Different number of nodes per layer

def compute_mse(model, x_test, y_test):
    predictions = model.predict(x_test)
    return np.mean((y_test - predictions) ** 2)

model = Network()
            
# Add hidden layers
model.add(Dense((d.seq_length, 32), activation=LeakyReLU()))
model.add(Dense((32, 32), activation=LeakyReLU()))
model.add(Dense((32, future_pred)))

# Compile model
model.compile(Loss.MSE(), Optimizers.ADAM(initLearningRate, 0.9, 0.999), stochasticGD=False)

num_samples_train = d.x_train.shape[0]
num_samples_test = d.x_test.shape[0]

# Training loop
for i in tqdm(range(epochs)):
    model.step(d.x_train.reshape(num_samples_train, d.seq_length * d.x_train.shape[2]), d.y_train)
    
    if i % sample_interval == 0:
        loss = model.evaluate(d.x_test.reshape(num_samples_test, d.seq_length * d.x_test.shape[2]), d.y_test)
        print(loss)
                    
print(" Epoch %d: loss=%.10f, %s=%.10f" % (i, loss))

print("Training complete!")


predictions = []
num_predictions = 50 

# Start with the first sequence of the TEST set
# xdata retains the shape (1, 20, 1) for the rolling logic
xdata = d.x_test[0].reshape(1, seq_length, 1)

for i in range(num_predictions):
    
    # --- CRITICAL STEP: Flatten the 1-sample input sequence ---
    # Shape (1, 20, 1) -> (1, 20)
    xdata_flat = xdata.reshape(1, seq_length) 
    
    # Predict using the flattened input
    pred = model.predict(xdata_flat)
    
    # Get the single normalized prediction value
    pred_value = pred[0][0] 
    predictions.append(pred_value)
    
    # --- Update the 3D sequence for the next step ---
    # The rolling and updating logic works on the 3D xdata
    xdata = np.roll(xdata, -1, axis=1) 
    xdata[0, -1, 0] = pred_value 

# Plot results (Your existing plotting logic that uses recoverY)
d.plotPrediction("", "Date", "Value", np.array(predictions).flatten())