import numpy as np
import pandas as pd
import re
import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import matplotlib.dates as mdates



class Data:
    """
    The main class for loading, preprocessing and plotting the data
    """

    def __init__(self, seq_length : int, future_pred : int, 
                 useDiffs : bool, normalize : bool = True, 
                 printInfo : bool = False):
        self.norm = normalize
        self.seq_length = seq_length
        self.future_pred = future_pred
        self.useDiffs = useDiffs
        self.printInfo = printInfo

    def loadCSV(self, path : str):
        """
        Load the data from a CSV
        """
        self.df = pd.read_csv(path)

        # Print information about the file
        if self.printInfo:
            print(f"Loaded CSV with {len(self.df)} rows.")
            print(self.df.head())

    def pickXYcolumn(self, xname : str, yname : str):
        """
        Decide which columns to pick, throughout this project: date and Close/Last
        These rows are preprocessed
        """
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
        """
        Create the sequences, using a sliding window, used in training, testing and validation of the models.
        """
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

        # Convert to numpy arrays and reshape
        self.x_train = np.expand_dims(np.array(X_seq_train), axis=2)
        self.x_test  = np.expand_dims(np.array(X_seq_test), axis=2)
        self.x_val   = np.expand_dims(np.array(X_seq_val), axis=2)
        
        self.y_train = np.array(Y_seq_train).squeeze()
        self.y_test = np.array(Y_seq_test).squeeze()
        self.y_val = np.array(Y_seq_val).squeeze()
        
        # Handle the edge case where future_pred=1 (squeeze might remove too many dims)
        if self.future_pred == 1:
            self.y_train = self.y_train.reshape(-1, 1)
            self.y_test = self.y_test.reshape(-1, 1)
            self.y_val = self.y_val.reshape(-1, 1)

        # Print dimensions
        if self.printInfo:
            print("X train shape: ", self.x_train.shape)
            print("X test shape:  ", self.x_test.shape)
            print("y train shape: ", self.y_train.shape)
            print("y test shape:  ", self.y_test.shape)

    def to_float(self, value : str):
        """
        Standardized way of extracting float from string containing value
        """
        match = re.search(r"[-+]?\d*\.?\d+", str(value))
        return float(match.group()) if match else np.nan
    
    def train_test_val_split(self, test_size : float, val_size : float):
        """
        Split data into train, test and validation sets 
        """
        # Calculate indices
        train_end = int(len(self.x) * (1 - test_size - val_size))
        test_end = int(len(self.x) * (1 - val_size))
        
        # Split Dates
        self.dates_train = self.x[:train_end]
        self.dates_test = self.x[train_end:test_end]
        self.dates_val = self.x[test_end:]

        # Split Values
        self.value_train = self.y[:train_end]
        self.value_test = self.y[train_end:test_end]
        self.value_val = self.y[test_end:]

        if self.printInfo:
            print(f"Split sizes -> Train: {len(self.value_train)}, Val: {len(self.value_val)}, Test: {len(self.value_test)}")

        # Normalize and create sequences
        if (self.norm):
            self.normalize()
    
        self.create_seqs()

    def normalize(self):
        """
        Normalizes train, test and validation data with the scaler trained on the training data using Standardscaler
        """
        self.scalerY = StandardScaler()
        # Reshape is needed for scaler, then flatten back
        self.value_train = self.scalerY.fit_transform(self.value_train.reshape(-1, 1)).flatten()
        self.value_test = self.scalerY.transform(self.value_test.reshape(-1, 1)).flatten()
        self.value_val = self.scalerY.transform(self.value_val.reshape(-1, 1)).flatten()

    def recoverX(self, xdata : list):
        """
        Recover date from the transformed date values
        """
        return [datetime.date.fromordinal(int(d)) for d in xdata]

    def recoverY(self, ydata : list):
        """
        Recover prices from scaled stock values
        """
        recoverYVals = ydata.copy()
        if self.norm:
            recoverYVals = self.scalerY.inverse_transform(recoverYVals.reshape(-1, 1)).flatten()
        return recoverYVals

    def plotPrediction(self, savepath : str, xlabel : str, ylabel : str, 
                       y_test_pred : np.array, diffs : bool = False, 
                       testVal : str = "test", specific_step : int = None):
        """
        Plot predicted, actual and baseline graph against each other. 
        """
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

        # If the user provides a specific step (e.g. 0), use it. 
        # Otherwise, default to the last step (prediction_length - 1)
        if specific_step is not None:
            step_idx = specific_step
        else:
            step_idx = self.future_pred - 1 

        # Use testing- og validation data depending on the user specification 
        if testVal == "test":
            num_samples = len(y_test_pred)
            x = self.recoverX(self.dates_test[:num_samples])
            actual = self.y_test[:num_samples, step_idx]            
        elif testVal == "val":
            num_samples = len(y_test_pred)
            x = self.recoverX(self.dates_val[:num_samples])
            actual = self.y_val[:num_samples, step_idx]

        # Handle single and multiple predictions in the future 
        if y_test_pred.ndim > 1:
            prediction_to_plot = y_test_pred[:, step_idx]
        else:
            prediction_to_plot = y_test_pred

        # Compute the naive model
        if not diffs:
            # If using normal data, the naive model is to predict the same as the previous day. 
            naiveModel = np.roll(actual, self.future_pred)
            naiveModel[:self.future_pred] = actual[:self.future_pred]
        else:
            # If using difference data, the naive model is to predict no change
            naiveModel = np.zeros_like(x)

        # Fix x-ticks 
        axes.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=4))
        axes.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

        # Plot
        axes.plot(x, self.recoverY(prediction_to_plot), label="Prediction", linestyle="--", linewidth=1)
        axes.plot(x, self.recoverY(actual), label="Actual", linestyle='dashed', linewidth=1)
        axes.plot(x, self.recoverY(np.array(naiveModel)), label="Naive", linestyle='dashed', linewidth=1)

        axes.set_ylabel(ylabel)
        axes.set_xlabel(xlabel)

        # Plot and save
        plt.tight_layout()
        plt.legend()
        fig.savefig(savepath, dpi=300, bbox_inches='tight', format='pdf')
        plt.show()
        plt.close(fig)


    def plot(self, savepath : str, xlabel : str, ylabel : str):
        """
        Plot the raw data
        """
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

        # Plot
        axes.plot(self.recoverX(self.dates_train), self.recoverY(self.value_train), label="Train")
        axes.plot(self.recoverX(self.dates_test), self.recoverY(self.value_test), label="Test")
        axes.plot(self.recoverX(self.dates_val), self.recoverY(self.value_val), label="Validation")

        axes.set_ylabel(ylabel)
        axes.set_xlabel(xlabel)

        # Fix x-ticks        
        axes.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=10))
        axes.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

        # Plot and save
        plt.tight_layout()
        plt.legend()
        fig.savefig(savepath, dpi=300, bbox_inches='tight', format='pdf')
        plt.show()
        plt.close(fig)

    def plotNaive(self, savepath : str, xlabel : str, ylabel : str, 
                       diffs : bool = False, testVal : str = "test",
                       specific_step : int = None):
        """
        Plot predicted, actual and baseline graph against each other. 
        """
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

        # If the user provides a specific step (e.g. 0), use it. 
        # Otherwise, default to the last step (prediction_length - 1)
        if specific_step is not None:
            step_idx = specific_step
        else:
            step_idx = self.future_pred - 1 

        # Use testing- og validation data depending on the user specification 
        if testVal == "test":
            num_samples = len(self.y_test)
            x = self.recoverX(self.dates_test[:num_samples])
            actual = self.y_test[:num_samples, step_idx]            
        elif testVal == "val":
            num_samples = len(self.y_val)
            x = self.recoverX(self.dates_val[:num_samples])
            actual = self.y_val[:num_samples, step_idx]


        # Compute the naive model
        if not diffs:
            # If using normal data, the naive model is to predict the same as the previous day. 
            naiveModel = np.roll(actual, self.future_pred)
            naiveModel[:self.future_pred] = actual[:self.future_pred]
        else:
            # If using difference data, the naive model is to predict no change
            naiveModel = np.zeros_like(x)

        # Fix x-ticks 
        axes.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=4))
        axes.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

        # Plot
        axes.plot(x, self.recoverY(actual), label="Actual", linestyle='dashed', linewidth=1)
        axes.plot(x, self.recoverY(np.array(naiveModel)), label="Naive", linestyle='dashed', linewidth=1)

        axes.set_ylabel(ylabel)
        axes.set_xlabel(xlabel)

        # Plot and save
        plt.tight_layout()
        plt.legend()
        fig.savefig(savepath, dpi=300, bbox_inches='tight', format='pdf')
        plt.show()
        plt.close(fig)