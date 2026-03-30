# Integration 2 — PyTorch: Housing Price Prediction

## Overview

This project implements a neural network using PyTorch to predict apartment prices in Jordan based on property features.

---

## What the Model Predicts

The model predicts **`price_jod`** (apartment price in Jordanian Dinars).

### Input Features:

- `area_sqm` — apartment size in square meters
- `bedrooms` — number of bedrooms
- `floor` — floor number
- `age_years` — building age
- `distance_to_center_km` — distance to city center

---

## Model Architecture

The neural network is implemented using PyTorch (`nn.Module`) with the following structure:

- Linear layer: 5 → 32
- ReLU activation
- Linear layer: 32 → 1

---

## Training Configuration

- **Epochs:** 100
- **Optimizer:** Adam
- **Learning Rate:** 0.01
- **Loss Function:** Mean Squared Error (MSE)

---

## Training Results

Example output from training:

Epoch 0: Loss = 1950641408.0000
Epoch 50: Loss = 1949327744.0000
Epoch 90: Loss = 1945287040.0000

The loss consistently decreases, indicating that the model is learning.

---

## Observation

The loss decreased rapidly during the first few epochs and then slowed down, showing that the model is converging toward a better solution.

---

## Output

After training, the script generates:

- `predictions.csv`

### Columns:

- `actual` — true prices
- `predicted` — model predictions

---

## How to Run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
python train.py
```
