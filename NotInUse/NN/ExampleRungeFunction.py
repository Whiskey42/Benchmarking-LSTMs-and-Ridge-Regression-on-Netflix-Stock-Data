import autograd.numpy as np

from Network import Network
from Activation import ReLU, Sigmoid, Softmax, Tanh
from Layers import Dense
from Loss import MSE, CrossEntropy
import Optimizers
from LearningRateScheduler import StepLR


from Metrics import ClassificationMetrics

from sklearn import datasets
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

np.random.seed(1)

X = np.linspace(-1, 1, 100).reshape(-1, 1)
y = (1 / (1 + 25 * np.power(X, 2))).reshape(-1, 1)

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)



# Define the model
initLearningRate = 0.02
model = Network()

model.add(Dense((x_train.shape[1], 2), activation=Sigmoid()))
model.add(Dense((2, y_train.shape[1]), activation=Sigmoid()))

lrScheduler = StepLR(initLearningRate, 0.99, 100)

model.compile(MSE(), Optimizers.ADAM(initLearningRate, 0.9, 0.999))#, lrScheduler=lrScheduler)

model.checkWithAutograd = False

# Train the model
epoch = 10000
for i in range(epoch):
    model.step(x_train, y_train)

    print(model.evaluate(x_test, y_test))

plt.scatter(x_test, y_test, label='True function')
plt.scatter(x_test, model.predict(x_test), label='Predicted function')
plt.legend()
plt.show()

