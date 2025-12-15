from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class DataLoader:
    def __init__(self, X, y, testSize = 0.2, randomState = 1, scale = True):
        X = X
        y = y
        self.X_train, self.X_test, self.y_train, self.y_test = self._split(X, y, testSize, randomState)
        if (scale):
            self.scaler = StandardScaler()
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test = self.scaler.transform(self.X_test)
    
    def _split(self, X, y, testSize, randomState):
        return train_test_split(X, y, test_size=testSize, random_state=randomState)  
    
    def transform(self, X):
        return self.scaler.transform(X)
    
    def inverse_transform(self, X):
        return self.scaler.inverse_transform(X)