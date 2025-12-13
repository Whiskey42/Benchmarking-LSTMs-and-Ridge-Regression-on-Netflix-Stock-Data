import numpy as np
# Need to change a function in scipy, as scipy.interp was removed in recent SciPy; scikit-plot still imports it.
import scipy as _scipy; _scipy.interp = np.interp
import scikitplot as skplt
import matplotlib.pyplot as plt

class ClassificationMetrics:
    def __init__(self, model, x_test, y_test):
        self.model = model
        self.x_test = x_test
        self.pred = model.predictClasses(x_test)
        self.y_test = y_test
        self.y_probas = model.predict(x_test)

    def oneFunctionToShowThemAll(self):
        self.ConfusionMatrix(show=False)
        self.ROCcurve(show=False)
        self.PrecisionRecall(show=False)
        self.CumulativeGain(show=False)
        plt.show()

    def ConfusionMatrix(self, show : bool = True):
        skplt.metrics.plot_confusion_matrix(self.y_test, self.pred, normalize=True, text_fontsize=12)
        if (show): plt.show()


    def ROCcurve(self, show : bool = True):
        skplt.metrics.plot_roc(self.y_test, self.y_probas)
        if (show): plt.show()

    def PrecisionRecall(self, show : bool = True):
        skplt.metrics.plot_precision_recall(self.y_test, self.y_probas)
        if (show): plt.show()

    def CumulativeGain(self, show : bool = True):
        print("Plotting Cumulative Gain Curve...")
        classes = np.unique(self.y_test)  # Unique classes in the test set
        n_samples = len(self.y_test)

        # Build fraction array including 0 so plot starts at (0,0)
        fraction = np.arange(0, n_samples + 1) / n_samples  # length n_samples+1, from 0 to 1

        plt.figure(figsize=(8,6))
        for k in classes:
            probs = self.y_probas[:, k]
            order = np.argsort(probs)[::-1] # descending by prob for class k
            sorted_true = (self.y_test[order] == k).astype(int)
            cum_pos = np.concatenate(([0], np.cumsum(sorted_true)))  # prepend zero
            total_pos = (self.y_test == k).sum()
            if total_pos == 0:
                continue
            gain = cum_pos / total_pos   
            plt.plot(fraction, gain, label=f'Class {k}')

        # Baseline (random selection) from 0..1
        plt.plot(fraction, fraction, 'k--', label='Baseline (random)')

        plt.xlabel('Fraction of sample (sorted by model confidence)')
        plt.ylabel('Gain (fraction of positives captured)')
        plt.title('Multiclass Cumulative Gain (one-vs-rest)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        if (show): plt.show()
