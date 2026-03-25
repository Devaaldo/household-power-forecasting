# Household Electric Power Consumption — Time Series Forecasting

Multivariate time series forecasting on the UCI Household Electric Power Consumption dataset using a Conv1D + LSTM hybrid deep learning model.

## Overview

This project forecasts the next 24 minutes of household electricity usage across 7 features, given the past 24 minutes as input. The model achieves an overall normalized MAE of **0.0299**, well below the target threshold of 0.055.

**Dataset:** [UCI ML — Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)
**Period:** December 2006 – November 2010 (2,075,259 minute-level readings)

## Features

- Global active power, reactive power, voltage, intensity
- Sub-metering 1, 2, 3 (kitchen, laundry, water heater/AC)

## Methodology

| Step | Details |
|------|---------|
| Preprocessing | Linear interpolation for missing values, MinMaxScaler (fit on train only) |
| Windowing | Sliding window: 24 past steps → 24 future steps |
| Architecture | Conv1D (causal) + MaxPooling + LSTM x2 + Dense + Reshape |
| Training | Adam (lr=1e-3), EarlyStopping, ReduceLROnPlateau |
| Split | 80% train / 20% validation |

## Results

| Feature | MAE | RMSE |
|---------|-----|------|
| Global Active Power | 0.2555 kW | 0.5324 |
| Global Reactive Power | 0.0711 kVAR | 0.0998 |
| Voltage | 0.9998 V | 1.3635 |
| Global Intensity | 1.1130 A | 2.2732 |
| Sub-metering 1 | 0.7565 Wh | 4.7501 |
| Sub-metering 2 | 0.7709 Wh | 3.9232 |
| Sub-metering 3 | 1.9005 Wh | 4.8392 |
| **Overall (normalized)** | **0.0299** | — |

## Project Structure

```
household-electric-power/
├── household-electric-power.ipynb   # Main notebook
├── household_power_consumption.txt  # Dataset (raw)
├── requirements.txt
└── .gitignore
```

## Getting Started

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run notebook
jupyter notebook household-electric-power.ipynb
```

> **Note:** The dataset can also be downloaded automatically via the Kaggle API. Ensure your `kaggle.json` credentials are in place before running the notebook.

## Requirements

See [requirements.txt](requirements.txt) for full dependency list.
