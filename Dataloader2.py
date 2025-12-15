import numpy as np
import pandas as pd
import re
import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import matplotlib.dates as mdates

class Data:
    def __init__(self, seq_length : int, future_pred : int, useDiffs : bool, normalize : bool = True):
        self.norm = normalize
        self.seq_length = seq_length
        self.future_pred = future_pred
        self.useDiffs = useDiffs

    def loadCSV(self, path):
        self.df = pd.read_csv(path)
        print(f"Loaded CSV with {len(self.df)} rows.")
        print(self.df.head())

    def pickXYcolumn(self, xname, yname):
        self.xraw = self.df[xname]
        self.yraw = self.df[yname]

        # Convert to date and float 
        self.xraw = pd.to_datetime(self.xraw, errors="coerce")
        price_series = self.yraw.apply(self.to_float)

        # Order the data from oldest to newest 
        price_series = price_series.iloc[::-1].reset_index(drop=True)
        self.xraw = self.xraw.iloc[::-1].reset_index(drop=True)

        if self.useDiffs:
            # Calculate Difference (Today - Yesterday)
            diffs = price_series.diff()
        else: 
            # Use the actual prices
            diffs = price_series

        # Remove nan values 
        valid_mask = ~np.isnan(diffs)
        self.y = np.array(diffs[valid_mask])
        self.xraw = self.xraw[valid_mask]
        
        # Convert dates to ordinals for plotting
        self.x = np.array(self.xraw.map(lambda d: float(d.toordinal())))

    def create_seqs(self):
        # TRAIN
        X_seq_train, Y_seq_train = [], []
        for i in range(len(self.value_train) - (self.seq_length + self.future_pred) + 1):
            X_seq_train.append(self.value_train[i : i + self.seq_length])
            Y_seq_train.append(self.value_train[i + self.seq_length : i + self.seq_length + self.future_pred])
        
        # TEST
        X_seq_test, Y_seq_test = [], []
        for i in range(len(self.value_test) - (self.seq_length + self.future_pred) + 1):
            X_seq_test.append(self.value_test[i : i + self.seq_length])
            Y_seq_test.append(self.value_test[i + self.seq_length : i + self.seq_length + self.future_pred])
        
        # VALIDATION
        X_seq_val, Y_seq_val = [], []
        for i in range(len(self.value_val) - (self.seq_length + self.future_pred) + 1):
            X_seq_val.append(self.value_val[i : i + self.seq_length])
            Y_seq_val.append(self.value_val[i + self.seq_length : i + self.seq_length + self.future_pred])

        # Convert to numpy arrays
        # X shape: (Samples, TimeSteps, Features)
        self.x_train = np.expand_dims(np.array(X_seq_train), axis=2)
        self.x_test  = np.expand_dims(np.array(X_seq_test), axis=2)
        self.x_val   = np.expand_dims(np.array(X_seq_val), axis=2)
        
        # Y shape: (Samples, FutureSteps) 
        # CRITICAL FIX: Do NOT reshape to (-1, 1). We want (Samples, 5) if future_pred=5.
        self.y_train = np.array(Y_seq_train).squeeze()
        self.y_test = np.array(Y_seq_test).squeeze()
        self.y_val = np.array(Y_seq_val).squeeze()
        
        # Handle the edge case where future_pred=1 (squeeze might remove too many dims)
        if self.future_pred == 1:
            self.y_train = self.y_train.reshape(-1, 1)
            self.y_test = self.y_test.reshape(-1, 1)
            self.y_val = self.y_val.reshape(-1, 1)

        print("X train shape: ", self.x_train.shape)
        print("X test shape:  ", self.x_test.shape)
        print("y train shape: ", self.y_train.shape)
        print("y test shape:  ", self.y_test.shape)

    def to_float(self, value):
        match = re.search(r"[-+]?\d*\.?\d+", str(value))
        return float(match.group()) if match else np.nan
    
    def train_test_val_split(self, test_size, val_size):        
        # Calculate indices
        train_end = int(len(self.x) * (1 - test_size - val_size))
        val_end = int(len(self.x) * (1 - test_size))
        
        # Split Dates
        self.dates_train = self.x[:train_end]
        self.dates_val = self.x[train_end:val_end]
        self.dates_test = self.x[val_end:]

        # Split Values
        self.value_train = self.y[:train_end]
        self.value_val = self.y[train_end:val_end]
        self.value_test = self.y[val_end:]

        print(f"Split sizes -> Train: {len(self.value_train)}, Val: {len(self.value_val)}, Test: {len(self.value_test)}")

        if (self.norm):
            self.normalize()
    
        self.create_seqs()

    def normalize(self):
        self.scalerY = StandardScaler()
        # Reshape is needed for scaler, then flatten back
        self.value_train = self.scalerY.fit_transform(self.value_train.reshape(-1, 1)).flatten()
        self.value_test = self.scalerY.transform(self.value_test.reshape(-1, 1)).flatten()
        self.value_val = self.scalerY.transform(self.value_val.reshape(-1, 1)).flatten()

    def recoverX(self, xdata):
        return [datetime.date.fromordinal(int(d)) for d in xdata]

    def recoverY(self, ydata):
        # NOTE: Since we are predicting 'Difference', this recovers the 'Scaled Difference' 
        # back to 'Real Dollar Difference', NOT the 'Real Price'.
        recoverYVals = ydata.copy()
        if self.norm:
            recoverYVals = self.scalerY.inverse_transform(recoverYVals.reshape(-1, 1)).flatten()
        return recoverYVals
    
    def plotPrediction(self, savepath, xlabel, ylabel, y_test_pred, testVal):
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
        FIG_WIDTH = COLUMNWIDTH_PT * INCHES_PER_PT*1.1
        FIG_HEIGHT = FIG_WIDTH * 0.6      # adjust aspect ratio
        STANDARD_LINEWIDTH = 1.5

        fig, axes = plt.subplots(1, 1, figsize=(FIG_WIDTH, FIG_HEIGHT))

        step_idx = -1 

        # 2. Extract the correct Actuals and Predictions based on 'test' or 'val'
        if testVal == "test":
            # Match lengths: Use exactly as many dates as we have predictions
            num_samples = len(y_test_pred)
            
            # Get Dates
            x = self.recoverX(self.dates_test[:num_samples])
            
            # Get Actuals: Slice the 'step_idx' column. Shape becomes (N,)
            actual = self.y_test[:num_samples, step_idx]
            
        elif testVal == "val":
            num_samples = len(y_test_pred)
            x = self.recoverX(self.dates_val[:num_samples])
            actual = self.y_val[:num_samples, step_idx]

        # 3. Extract Prediction: Handle 2D (multi-step) vs 1D (single-step) output
        if y_test_pred.ndim > 1:
            prediction_to_plot = y_test_pred[:, step_idx]
        else:
            prediction_to_plot = y_test_pred

        # 4. Plot (Recovering Y scales back to real units)
        axes.plot(x, self.recoverY(prediction_to_plot), label=f"Prediction")
        axes.plot(x, self.recoverY(actual), label="Actual")

        axes.set_ylabel(ylabel)
        axes.set_xlabel(xlabel)

        locator = mdates.AutoDateLocator()
        axes.xaxis.set_major_locator(locator)
        axes.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        plt.tight_layout()
        plt.legend()
        fig.savefig(savepath, dpi=300, bbox_inches='tight', format='pdf')
        plt.show()
        plt.close(fig)

    def plotPrediction2(self, savepath, xlabel, ylabel, y_test_pred, testVal="test", specific_step=None):
        mpl.rcParams.update({
            "font.family": "serif", 
            "font.size": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        })

        COLUMNWIDTH_PT = 246.0
        INCHES_PER_PT = 1/72.27
        FIG_WIDTH = COLUMNWIDTH_PT * INCHES_PER_PT
        FIG_HEIGHT = FIG_WIDTH * 0.6
        
        fig, axes = plt.subplots(1, 1, figsize=(FIG_WIDTH, FIG_HEIGHT))

        # --- LOGIC UPDATE ---
        # If the user provides a specific step (e.g. 0), use it. 
        # Otherwise, default to the last step (prediction_length - 1)
        if specific_step is not None:
            step_idx = specific_step
        else:
            step_idx = self.future_pred - 1 

        if testVal == "test":
            num_samples = len(y_test_pred)
            x = self.recoverX(self.dates_test[:num_samples])
            # Slice the column corresponding to the step we are comparing against
            actual = self.y_test[:num_samples, step_idx]
            
        elif testVal == "val":
            num_samples = len(y_test_pred)
            x = self.recoverX(self.dates_val[:num_samples])
            actual = self.y_val[:num_samples, step_idx]

        # Handle 1D (Free Run) vs 2D (Standard) predictions
        if y_test_pred.ndim > 1:
            prediction_to_plot = y_test_pred[:, step_idx]
        else:
            prediction_to_plot = y_test_pred

        # Compute the naive model
        naiveModel = np.roll(actual, self.future_pred)
        naiveModel[:self.future_pred] = actual[:self.future_pred]

        # Plot
        axes.plot(x, self.recoverY(prediction_to_plot), label="Prediction")
        axes.plot(x, self.recoverY(actual), label="Actual")
        axes.plot(x, self.recoverY(np.array(naiveModel)), label="Naive")

        axes.set_ylabel(ylabel)
        axes.set_xlabel(xlabel)


        plt.tight_layout()
        plt.legend()
        plt.show()
        plt.close(fig)

    def plot(self, savepath, xlabel, ylabel):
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

        fig, axes = plt.subplots(1, 1, figsize=(FIG_WIDTH, FIG_HEIGHT))

        axes.plot(self.recoverX(self.dates_train), self.recoverY(self.value_train), label="Train")
        axes.plot(self.recoverX(self.dates_test), self.recoverY(self.value_test), label="Test")
        axes.plot(self.recoverX(self.dates_val), self.recoverY(self.value_val), label="Validation")

        axes.set_ylabel(ylabel)
        axes.set_xlabel(xlabel)

        import matplotlib.dates as mdates
        
        # 1. Use a Date Locator: Ensures ticks land on actual dates
        locator = mdates.AutoDateLocator()
        
        # 2. Limit the number of ticks displayed (e.g., maximum of 10 ticks)
        # We use MaxNLocator which finds a nice spacing for the labels.
        # MaxNLocator(10) tries to ensure there are no more than 10 ticks.
        axes.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=10))

        # 3. Format the dates nicely (e.g., 'Jan 2024')
        axes.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

        plt.tight_layout()
        plt.legend()
        #fig.savefig(savepath, dpi=300, bbox_inches='tight', format='pdf')
        plt.show()
        plt.close(fig)