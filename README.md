# Household Electric Power Consumption — Time Series Forecasting

Multivariate time series forecasting on the UCI Household Electric Power Consumption dataset using a Conv1D + LSTM hybrid deep learning model.

## Overview

This project forecasts the next 24 minutes of household electricity consumption across 7 features given the past 24 minutes as input. The model achieves an overall normalized MAE of **0.0299**, significantly below the target threshold of 0.055.

- **Dataset:** [UCI ML — Household Electric Power Consumption](https://www.kaggle.com/datasets/uciml/electric-power-consumption-data-set)
- **Period:** December 2006 – November 2010 (2,075,259 minute-level readings)
- **Task:** Multivariate sequence-to-sequence forecasting

## Model Architecture

| Component | Details |
|-----------|---------|
| Feature Extraction | Conv1D (causal, 64 filters, kernel=3) + MaxPooling1D |
| Temporal Modeling | LSTM (64 units) + LSTM (32 units) |
| Output | Dense + Reshape to (N_future, N_features) |
| Loss | Mean Absolute Error (MAE) |
| Optimizer | Adam (lr=1e-3) |
| Callbacks | EarlyStopping, ReduceLROnPlateau |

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
├── notebooks/
│   ├── household-electric-power.ipynb   # Main analysis and training notebook
│   └── household_power_consumption.txt  # Dataset (auto-downloaded via Kaggle API)
├── models/                              # Saved model weights (generated on run)
├── figures/                             # Saved plots (generated on run)
├── requirements.txt
├── .gitignore
└── README.md
```

> **Note:** The dataset file is excluded from this repository via `.gitignore` due to its size (~127 MB). It is downloaded automatically by the notebook on first run via the Kaggle API.

## Getting Started

```bash
# Clone the repository
git clone https://github.com/<your-username>/household-power-forecasting.git
cd household-power-forecasting

# Create and activate virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Launch the notebook (run from the notebooks/ directory)
cd notebooks
jupyter notebook household-electric-power.ipynb
```

> **Kaggle API:** The notebook downloads the dataset automatically using the Kaggle API. Ensure your `kaggle.json` credentials are configured at `~/.kaggle/kaggle.json` before running.

## Requirements

Python 3.10+ is recommended. See [requirements.txt](requirements.txt) for the full dependency list.
