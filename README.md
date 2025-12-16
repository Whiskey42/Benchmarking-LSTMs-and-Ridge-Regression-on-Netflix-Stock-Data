# FYS-STK3155_Project3
---

## Description

This reporistory contains code to train and test RNN models with RNN for predicting stock prices in time series data. We do a parameter search to find the optimal model and test different approaches to predicting time series data.  


## Table of Contents
- [Project prerequisites](#project-prerequisites)
- [Installation](#installation)
- [Folder Structure](#folder-structure)
- [Description of Crucial Files](#description-of-crucial-files)
- [Workflow](#workflow)

## Project Prerequisites
Before installation, make sure you have:
- Python 3.10 or higher
- pip 22+
- Git

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.uio.no/maxfo/FYS-STK3155_Project3.git
   cd FYS-STK3155_Project3
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the project (see [workflow](#workflow)):
   
   Running `.py` files:
   ```bash
   python file_name.py
   ```

## Folder Structure

### `data/`
- **Purpose:** Contains all Python files with functions, as well as demonstration notebooks.
- **You can add:** New `.py` files with functions in order to run different experiemnts.
- **Avoid:** Removing files from this folder, as they are necessary for generating results.

---

#### `experimentsNotebooks`
- **Purpose:** Contains all `.py` files with the code needed for creating a Neural Network. 
- **You can add:** New `.py` files with new classes or functionality.
- **Avoid:** Removing files from this folder, as they are necessary for generating results.

---

#### `models`
- **Purpose:** Contains all `.ipynb` files showing how to do experiments with the neural networks. 
- **You can add:** New `.ipynb` files with experiments and implementations.
- **Avoid:** Removing files from this folder, as they are necessary for generating results.

---

#### `results`
- **Purpose:** Contains all `.ipynb` files showing how to do experiments with the neural networks. 
- **You can add:** New `.ipynb` files with experiments and implementations.
- **Avoid:** Removing files from this folder, as they are necessary for generating results.

---

### `README.md`
- **Purpose:** This file provides project context and documentation.
- **You can add:** Setup instructions, usage examples, or contribution guidelines.
- **Avoid:** Leaving it outdated when major changes are made.
---

### `A New Scope: Neural Networks with the Runge Function and MNIST.pdf`
- **Purpose:** The written report based on this repository
- **You can:** Read it for a detailed explanation of the implementation and findings
- **Avoid:** Using the contents of this file without citing it properly
---

## Description of Crucial Files
### Files in `/`
- `Dataloader.py`- Containins the `Network` class: add layers, forward/backpropagation, training step, predict/evaluate.
- `testModelSizeModels.py`- Implementation of the `Network` class through a minimal Iris classification demo: shows how to build, train, evaluate and plot.
- `testWindowSizeModels.py`- Contains the `Dense` class for creating dense layers used in the neural network.


## Workflow
1. Run one of the files `ExampleClassification.py` or `ExampleRungeFunction.py` to see how you can create a neural network for different purpouses.
2. Try different optimizers and learning rates and see how this affects the results.
3. Compare the results with Autograd by setting `model.checkWithAutograd = True`.
4. Upload your own dataset and try to implement a neural network.

A Neural Network can be built in the following way:
```python
model = Network() # define the model

# Define the layers
layer1 = Dense((inshape1, outshape1), activation=ReLU())
layer2 = Dense((outshape1, outshape2), activation=Sigmoid())
...

# Add layers 
model.add(layer1)
model.add(layer2)
...

# Define the loss and the optimizer 
loss = MSE()
optimizer = ADAM(learningRate, beta1, beta2)

# Compile the model 
model.compile(loss, optimizer)

# To check against autograd 
model.checkWithAutograd = False

# Get information about the model
model.summary()
print("="*60)
model.specifics()

# Do one iteration of training 
model.step(x_trian, y_train)

# Evaluate the model
model.evaluate(x_test, y_test)

# Define classes 
classes = [1, 2, 3]
model.defineClasses(classes)

# Use the model
model.predict(data)
model.predictClasses(data) # requires classes to be defined 
```

## Authors
Yang Liu, Max Følstad-Andersen, Hallvard Hareide & William Schjerve Moe