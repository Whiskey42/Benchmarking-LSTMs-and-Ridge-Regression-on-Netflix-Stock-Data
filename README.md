# FYS-STK3155_Project3
---

## Description

This repository contains code to train and test LSTM models for predicting stock prices in time series data. We do a parameter search to find the optimal model and test different approaches to predicting time series data.  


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
- **Purpose:** Contains the data used in the experiment; Netflix stock values between 2015 and 2025 in CSV format.
- **You can add:** Other data files with the same format to predict on different time series. 
- **Avoid:** Removing files from this folder, as they are necessary for generating results.

---

#### `experimentsNotebooks/`
- **Purpose:** Contains all `.ipynb` files with the code needed for creating the results.
- **You can add:** New `.ipynb` files with further experiments.
- **Avoid:** Removing files from this folder, as they are necessary for generating results.

---

#### `models/`
- **Purpose:** Contains all `.keras` files, each being a Tensorflow model for an experiment. 
- **You can add:** New `.keras` files by running further experiments.
- **Avoid:** Removing files if you do not wish to re-run the training of the experiments.

---

#### `results/`
- **Purpose:** Contains all `.pdf` files, each being one result. 
- **You can add:** New `.pdf` files by running further experiments.
- **Avoid:** Removing files if you do not wish to re-run the experiments.

---

### `README.md`
- **Purpose:** This file provides project context and documentation.
- **You can add:** Setup instructions, usage examples, or contribution guidelines.
- **Avoid:** Leaving it outdated when major changes are made.
---

### `The Market Strikes Back: Benchmarking LSTMs and Ridge Regression on Netflix Stock Data.pdf`
- **Purpose:** The written report based on this repository
- **You can:** Read it for a detailed explanation of the implementation and findings
- **Avoid:** Using the contents of this file without citing it properly
---

## Description of Crucial Files
### Files in `/`
- `Dataloader.py`- Contains the main class for loading, preprocessing and displaying data. 
- `testModelSizeModels.py`- Helper functions for running experiments testing model size. 
- `testWindowSizeModels.py`- Helper functions for running experiments testing window size. 


## Workflow
1. Run one of the files `showcasingModel.ipynb` or `showcasingModelDiffs.ipynb` to see how to use the data loader class.
2. Run the other notebooks to see Tensorflow implementations of LSTM networks and test different parameters.
3. Upload your own dataset with the same format as `netflix.csv` and try to predict future values for your time series data.


## Authors
Yang Liu, Max Følstad-Andersen, Hallvard Hareide & William Schjerve Moe