import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from Dataloader2 import Data 
from sklearn.linear_model import Ridge



np.random.seed(1)
seq_length = 20
future_pred = 1

#Load data
d = Data(seq_length, future_pred,False)
d.loadCSV("data/netflix.csv")
d.pickXYcolumn("Date", "Close/Last")
d.train_test_val_split(0.2, 0.1)


#Reshape inputs for Ridge
X_train = d.x_train.reshape(d.x_train.shape[0],-1)
X_val = d.x_val.reshape(d.x_val.shape[0],-1)
X_test = d.x_test.reshape(d.x_test.shape[0],-1)


#Targets 
y_train = d.y_train.ravel()
y_val   = d.y_val.ravel()
y_test  = d.y_test.ravel()

#Ridge Regression
ridge  = Ridge(alpha =0.001)
ridge.fit(X_train, y_train)
y_pred = ridge.predict(X_test)


y_pred_real = d.recoverY(y_pred)
y_test_real = d.recoverY(y_test)

rmse_real = root_mean_squared_error(y_test_real, y_pred_real)
rmse = root_mean_squared_error(y_test, y_pred)
mae  = mean_absolute_error(y_test, y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"Real RMSE: {rmse_real:.4f}")

d.plotPrediction(savepath=None, xlabel="Date", ylabel="Netflix Close Price",y_test_pred=y_pred.reshape(-1, 1),testVal = "test")




lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
rmse_vals = []


best_lamb = None
best_rmse = float("inf")

for l in lambdas:
    model = Ridge(alpha=l)
    model.fit(X_train, y_train)
    
    val_pred = model.predict(X_val)
    rmse = root_mean_squared_error(y_val, val_pred)
    print(rmse)
    rmse_vals.append(rmse)
    
    if rmse < best_rmse:
        best_rmse = rmse
        best_lamb = l

print("Best lambda:", best_lamb)
plt.xscale("log")
plt.plot(lambdas, rmse_vals)
plt.show()