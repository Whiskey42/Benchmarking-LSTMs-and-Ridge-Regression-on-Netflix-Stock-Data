import numpy as np
import pandas as pd
import regex as re
import datetime
import matplotlib as mpl
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class Data:
    def __init__(self, seq_length : int, future_pred : int, normalize : bool = True):
        self.norm = normalize
        self.seq_length = seq_length
        self.future_pred = future_pred

    def loadCSV(self, path):
        self.df = pd.read_csv(path)
        print(self.df.head())

    def pickXYcolumn(self, xname, yname):
        self.xraw = self.df[xname]
        self.yraw = self.df[yname]

        self.xraw = pd.to_datetime(self.xraw, errors="coerce")
        self.y = np.array(self.yraw.apply(self.to_float))
        self.x = np.array(self.xraw.map(lambda d: float(d.toordinal())))

    def create_seqs(self):
        X_seq_train, Y_seq_train = [], []
        for i in range(len(self.value_train) - (self.seq_length + self.future_pred) + 1):
            X_seq_train.append(self.value_train[i:i+self.seq_length])
            Y_seq_train.append(self.value_train[i+self.seq_length:i+(self.seq_length + self.future_pred)])
        print(len(Y_seq_train), len(Y_seq_train[0]))
        
        X_seq_test, Y_seq_test = [], []
        for i in range(len(self.value_test) - (self.seq_length + self.future_pred) + 1):
            X_seq_test.append(self.value_test[i:i+self.seq_length])
            Y_seq_test.append(self.value_test[i+self.seq_length:i+(self.seq_length + self.future_pred)])
        
        X_seq_val, Y_seq_val = [], []
        for i in range(len(self.value_val) - (self.seq_length + self.future_pred) + 1):
            X_seq_val.append(self.value_val[i:i+self.seq_length])
            Y_seq_val.append(self.value_val[i+self.seq_length:i+(self.seq_length + self.future_pred)])

        self.x_train = np.expand_dims(np.array(X_seq_train), axis=2)
        self.x_test  = np.expand_dims(np.array(X_seq_test), axis=2)
        self.x_val   = np.expand_dims(np.array(X_seq_val), axis=2)
        self.y_train = np.array(Y_seq_train)
        self.y_test = np.array(Y_seq_test)
        self.y_val = np.array(Y_seq_val)

        print("Data train shape: ", self.x_train.shape)
        print("Data test shape: ", self.x_test.shape)
        print("Data validation shape: ", self.x_val.shape)

    def to_float(self, value):
        match = re.search(r"[-+]?\d*\.?\d+", str(value))
        return float(match.group()) if match else np.nan
    
    def train_test_val_split(self, test_size, val_size):
        val_end = int(len(self.x) * val_size)
        train_start = int(len(self.x) * (test_size + val_size))

        self.dates_val = self.x[:val_end]
        self.dates_test = self.x[val_end:train_start]
        self.dates_train = self.x[train_start:]
        self.value_val = self.y[:val_end]
        self.value_test = self.y[val_end:train_start]
        self.value_train = self.y[train_start:]

        print("Data train: ", self.value_train.shape[0])
        print("Data test: ", self.value_test.shape[0])
        print("Data validation: ", self.value_val.shape[0])

        if (self.norm):
            self.normalize()
    
        self.create_seqs()

    def normalize(self):
        self.scalerY = StandardScaler()
        self.value_train = self.scalerY.fit_transform(self.value_train.reshape(-1, 1))
        self.value_test = self.scalerY.transform(self.value_test.reshape(-1, 1))
        self.value_val = self.scalerY.transform(self.value_val.reshape(-1, 1))

    def recoverX(self, xdata):
        return [datetime.date.fromordinal(int(d)) for d in xdata]

    def recoverY(self, ydata):
        recoverYVals = ydata.copy()
        if self.norm:
            recoverYVals = self.scalerY.inverse_transform(recoverYVals.reshape(-1, 1)).flatten()
        return recoverYVals
    
    def plotPrediction(self, savepath, xlabel, ylabel, y_test_pred):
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

        axes.plot(self.recoverX(self.dates_test[:len(y_test_pred)]), self.recoverY(y_test_pred), label="Prediction")
        axes.plot(self.recoverX(self.dates_test[:len(y_test_pred)]), self.recoverY(self.x_test[-1]), label="Actual")

        axes.set_ylabel(ylabel)
        axes.set_xlabel(xlabel)

        plt.tight_layout()
        plt.legend()
        #fig.savefig(savepath, dpi=300, bbox_inches='tight', format='pdf')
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

        plt.tight_layout()
        plt.legend()
        #fig.savefig(savepath, dpi=300, bbox_inches='tight', format='pdf')
        plt.show()
        plt.close(fig)
