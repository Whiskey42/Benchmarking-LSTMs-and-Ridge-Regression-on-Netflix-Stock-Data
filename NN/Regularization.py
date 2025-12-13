import numpy as np

class Regularizer:
    def __init__(self):
        self.regularizers = []

    def add(self, regulizer):
        self.regularizers.append(regulizer)

    def __call__(self, W):
        total = 0
        for regulizer in self.regularizers:
            total += regulizer(W)
        return total
    
    def forward(self, weights):
        total = 0
        for regulizer in self.regularizers:
            total += regulizer.forward(weights)
        return total
    
    def __str__(self):
        output = ""
        for regulizer in self.regularizers:
            output += f"{regulizer}"
        return output

class L1:
    def __init__(self, lmbda = 1e-4):
        self.lmbda = lmbda

    def __call__(self, W):
        return self.lmbda*np.sign(W)
    
    def forward(self, weights : list):
        total = 0
        for W in weights:
            total += self.lmbda*np.sum(np.abs(W))
        return total

    def __str__(self):
        return f" L1({self.lmbda}) "

class L2:
    def __init__(self, lmbda = 1e-4):
        self.lmbda = lmbda

    def __call__(self, W):
        return self.lmbda*2*W

    def forward(self, weights : list):
        total = 0
        for W in weights:
            total += self.lmbda*np.sum(np.power(W, 2))
        return total

    def __str__(self):
        return f" L2({self.lmbda}) "
    