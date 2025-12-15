import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
from Dataloader2 import Data 
from sklearn.linear_model import Ridge, LinearRegression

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


#Finding the best lambda val
lambdas = np.logspace(-20, 1, 6)
rmse_vals = []


best_lamb = None
best_rmse = np.inf

for lam in lambdas:
    model = Ridge(alpha=lam)
    model.fit(X_train, y_train)
    
    val_pred = model.predict(X_val)
    rmse = root_mean_squared_error(y_val, val_pred)
    print(rmse)
    rmse_vals.append(rmse)
    
    if rmse < best_rmse:
        best_rmse = rmse
        best_lamb = lam




#Ridge Regression
ridge  = Ridge(alpha =best_lamb)
ridge.fit(X_train, y_train)
y_pred = ridge.predict(X_test)

#Recover real price scale
y_pred_real = d.recoverY(y_pred)
y_test_real = d.recoverY(y_test)

#Metrics
rmse_real = root_mean_squared_error(y_test_real, y_pred_real)
rmse = root_mean_squared_error(y_test, y_pred)
mae  = mean_absolute_error(y_test, y_pred)

print("Ridge Results")
print(f"RMSE: {rmse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"Real RMSE: {rmse_real:.4f}")

d.plotPrediction(savepath="Ridge.pdf", xlabel="Date", ylabel="Netflix Close Price",y_test_pred=y_pred.reshape(-1, 1),testVal = "test")

# Train OLS
ols = LinearRegression()
ols.fit(X_train, y_train)

# Predict
y_pred = ols.predict(X_test)

# Recover real price scale
y_pred_real = d.recoverY(y_pred)
y_test_real = d.recoverY(y_test)

# Metrics
rmse_real = root_mean_squared_error(y_test_real, y_pred_real)
rmse = root_mean_squared_error(y_test, y_pred)
mae  = mean_absolute_error(y_test, y_pred)

print("OLS Results")
print(f"RMSE:      {rmse:.4f}")
print(f"MAE:       {mae:.4f}")
print(f"Real RMSE: {rmse_real:.4f}")

# Plot
d.plotPrediction(
    savepath="OLS.pdf",
    xlabel="Date",
    ylabel="Netflix Close Price",
    y_test_pred=y_pred.reshape(-1, 1),
    testVal="test"
)


#Plott lambdas
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

COLUMNWIDTH_PT = 246.0
INCHES_PER_PT = 1 / 72.27
FIG_WIDTH = COLUMNWIDTH_PT * INCHES_PER_PT
FIG_HEIGHT = FIG_WIDTH * 0.6

fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

ax.plot(lambdas, rmse_vals, marker="o")
ax.set_xscale("log")
ax.set_xlabel(r"$\lambda$")
ax.set_ylabel("RMSE")
ax.axvline(best_lamb, linestyle="--", linewidth=1, label="Best λ")

fig.tight_layout()
plt.savefig("lamdavals.pdf")
plt.show()