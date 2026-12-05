# Heatwave Risk Prediction

Forecasts the **next day's maximum temperature** and whether that day will be a **heatwave**, for six Indian cities. It uses deep learning models (LSTM, GRU and CNN-LSTM) trained on IMD gridded temperature data. A Streamlit app turns each forecast into a simple early warning with safety advice.

![Forecast example](plots/forecast_example.png)

## Data

- **Source:** India Meteorological Department (IMD) gridded daily max/min temperature (1° × 1°), downloaded with [`imdlib`](https://pypi.org/project/imdlib/)
- **Years:** 2010–2024
- **Cities:** Delhi, Jaipur, Lucknow, Ahmedabad, Nagpur, Hyderabad (nearest grid point)
- Small gaps (up to 3 days) are filled by interpolation, and missing values (`99.9`) are dropped.

### Heatwave label
Based on the IMD definition. A day is a heatwave if:
- max temp ≥ 40 °C **and** it is ≥ 4.5 °C above the normal for that day, **or**
- max temp ≥ 45 °C

The "normal" is the average for that calendar day across the **training years only**, smoothed with a 15-day rolling window. Test data is never used to build it, so nothing leaks from the test years.

## Approach

| Step | Details |
|---|---|
| Input | Last **7 days** of `max_temp`, `min_temp`, `anomaly`, plus day-of-year encoded as `sin`/`cos` |
| Split | By year: last 2 years = test, 2 years before that = validation, rest = train |
| Models | 2-layer **LSTM**, 2-layer **GRU**, **CNN-LSTM** (Conv1D + LSTM) |
| Output | Multi-task head: temperature regression + heatwave classification |
| Loss | `MSE` (temperature) + `BCEWithLogits` (heatwave), with `pos_weight` to handle rare heatwave days |
| Training | Adam, lr 1e-3, 30 epochs, batch 64; best checkpoint by validation loss |
| Ablation | LSTM trained **without** the weighted loss, to measure the effect of class weighting |
| Baseline | Persistence: "tomorrow = today" |

## Results (test years)

| Model | MAE (°C) | RMSE (°C) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline (today = tomorrow) | 0.953 | 1.330 | 0.778 | 0.778 | **0.778** |
| LSTM | 0.964 | 1.327 | 0.248 | 1.000 | 0.397 |
| GRU | 0.947 | 1.315 | 0.237 | 1.000 | 0.383 |
| CNN-LSTM | 0.936 | 1.309 | 0.223 | 1.000 | 0.365 |
| LSTM (no weighted loss) | **0.909** | **1.278** | 0.000 | 0.000 | 0.000 |

![Model comparison](plots/model_comparison.png)

### What the results show
- **Temperature:** all models forecast the next day's max temperature to within about **1 °C** (MAE). CNN-LSTM and the unweighted LSTM do slightly better than the persistence baseline.
- **Class imbalance matters:** without the weighted loss, the LSTM **never predicts a heatwave** (recall 0). With weighting, the models catch **every** heatwave day (recall 1.0).
- **Trade-off:** that perfect recall comes with many false alarms (precision about 0.24). For an early-warning system, a missed heatwave costs more than a false alarm, so high recall is the priority. Even so, the simple persistence baseline still has a better F1.
- **Next steps:** tune the decision threshold on validation data instead of using a fixed 0.5, add more input variables (humidity, wind, land-surface temperature), and use more cities to get more heatwave examples.

![Training curves](plots/training_curves.png)

## Project structure

```
├── download_data.py   # Download IMD grids and build heatwave_data.csv
├── data.py            # Load data, compute normals/anomaly, label heatwaves, make 7-day sequences
├── model.py           # LSTM, GRU, CNN-LSTM with a shared multi-task head
├── train.py           # Train all models + ablation, save checkpoints and history
├── evaluate.py        # Test-set metrics vs. baseline, write results.csv and plots
├── app.py             # Streamlit early-warning dashboard
├── heatwave_data.csv  # Processed daily data (city, date, max/min temp)
├── models/            # Trained checkpoints (.pth) + training history
├── plots/             # Generated figures
└── results.csv        # Final test metrics
```

## How to run

```bash
pip install -r requirements.txt

python download_data.py   # optional: heatwave_data.csv is already included
python train.py           # trains LSTM, GRU, CNN-LSTM and the ablation run
python evaluate.py        # prints the metrics table and saves plots
streamlit run app.py      # opens the dashboard
```

## Streamlit app

- Choose a **city**, a **model** and a **date** from the test period
- See today's max temp, the normal for that day, and the anomaly
- Get the **predicted max temperature** and the **heatwave probability** for the next day
- See colour-coded advice (heatwave / very hot / normal), a 30-day temperature chart and the model comparison table

## Tech stack
Python · PyTorch · pandas · NumPy · Matplotlib · Streamlit · imdlib
