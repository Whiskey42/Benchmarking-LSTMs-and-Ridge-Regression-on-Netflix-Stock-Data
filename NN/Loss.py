import autograd.numpy as np
from abc import ABC, abstractmethod

class Loss(ABC):
    @abstractmethod
    def __call__(self, predict : np.array, target : np.array) -> float:
        pass
    @abstractmethod
    def derivative(self, predict : np.array, target : np.array) -> float:
        pass
    @abstractmethod
    def __str__(self) -> str:
        pass

class MSE(Loss):
    def __call__(self, predict : np.array, target : np.array) -> float:
        return np.mean((predict - target) ** 2)

    def derivative(self, predict : np.array, target : np.array) -> float:
        return 2*(predict - target)/target.size
        #return 2*(predict - target)/target.shape[0]
    
    def __str__(self) -> str:
        return "MSE"

class CrossEntropy(Loss):
    def __call__(self, predict : np.array, target : np.array) -> float:
        return np.mean(-target * np.log(predict))

    def derivative(self, predict : np.array, target : np.array) -> float:
        return (predict - target) / (predict.size)
    
    def __str__(self) -> str:
        return "Cross entropy"