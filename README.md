# EnergyLens

[![EnergyLens CI](https://github.com/MRSUR3/EnergyLens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/MRSUR3/EnergyLens/actions/workflows/ci.yml)

**Live application:** [Launch EnergyLens](https://energylens-forecasting.streamlit.app/)

**One-hour-ahead appliance energy consumption forecasting and historical consumption analytics.**

EnergyLens is an end-to-end machine learning project that transforms hourly appliance energy readings into a next-hour forecast, interactive consumption visualisations and transparent model evaluation. It combines time-series regression, a trained Random Forest model, a modular Python backend and a Streamlit dashboard.

## Project at a glance

| Item | Details |
| --- | --- |
| Problem | Time-series regression |
| Target | Appliance energy consumption (Wh per hour) |
| Forecast horizon | One hour ahead |
| Minimum input history | 24 consecutive hourly readings |
| Final model | Optimised Random Forest Regressor (500 trees, 11 features) |
| Test RMSE | 304.89 Wh |
| Improvement over persistence | 14.76% lower test RMSE |
| Interface | Streamlit |

## Application Preview

### Next-hour energy forecasting

![Forecast and KPIs](docs/screenshots/overview-forecast.png)

### Consumption history and forecast

![Consumption history](docs/screenshots/overview-history.png)

### Historical consumption analytics

![Consumption analytics](docs/screenshots/consumption-analytics.png)

### Model evaluation

![Model performance](docs/screenshots/model-performance.png)

## Dashboard

- **Overview:** upload a CSV or load the sample dataset, validate historical readings, generate a next-hour forecast, inspect key metrics, explore the consumption chart and export results.
- **Consumption Analytics:** examine historical totals, daily and hourly patterns, weekly heatmaps and weekday/weekend comparisons.
- **Model Performance:** inspect held-out test results, model comparisons, residuals, feature importance and peak-detection limitations using the saved evaluation artifacts.
- **About EnergyLens:** understand the project methodology, data requirements and appropriate use of the model.

## Machine learning methodology

### Model development notebook

The complete machine learning workflow, including
exploratory data analysis, feature engineering,
model comparison, hyperparameter optimisation and
final evaluation, is documented in the
[EnergyLens Model Development notebook](notebooks/EnergyLens_Model_Development.ipynb).

The notebook contains the original recorded research results,
while the application uses separately verified deployment
artifacts.

### Dataset and exploratory analysis

The project uses the [Appliances Energy Prediction dataset](https://doi.org/10.24432/C5VC8G) from the UCI Machine Learning Repository. The original dataset contains 19,735 observations recorded at 10-minute intervals and includes appliance energy measurements, environmental readings and weather variables.

For this project, the appliance energy readings were aggregated to hourly totals. Exploratory analysis identified a right-skewed consumption distribution, time-of-day patterns and occasional large consumption peaks. These peaks were retained because they represent meaningful energy-use events.

### Feature engineering and model selection

The forecasting approach uses historical consumption and calendar information available at prediction time. Lagged consumption features capture recent history and daily seasonality; sine and cosine encodings represent cyclical time-of-day patterns without treating midnight as a discontinuity.

The development process included:

1. A persistence baseline that predicts the most recent observed hourly consumption.
2. Linear Regression, Decision Tree, Random Forest, Gradient Boosting and XGBoost comparisons.
3. Feature ablation experiments involving additional lags, rolling statistics, cyclical encoding and historical weather.
4. Time-ordered cross-validation and hyperparameter optimisation of the strongest candidate models.
5. Selection of the optimised Random Forest and evaluation on a chronological held-out test set.

The final model uses 11 input features. Its selected hyperparameters are:

| Hyperparameter | Value |
| --- | --- |
| `n_estimators` | 500 |
| `max_depth` | 15 |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 4 |
| `max_features` | `log2` |

Forecast features are constructed from the available historical observations and the next forecast timestamp. The inference engine checks feature compatibility and validates the generated prediction.

## Held-out test performance

The following results are from the saved chronological test set of **490 observations**. They are not estimates of performance on newly uploaded data.

| Model | MAE (Wh) | RMSE (Wh) | R² |
| --- | ---: | ---: | ---: |
| Persistence baseline | 187.57 | 357.69 | 0.293 |
| **Optimised Random Forest** | **174.03** | **304.89** | **0.486** |

The optimised Random Forest reduced test RMSE by **14.76%** compared with the persistence baseline. It also improved MAE and R², suggesting that the model captures useful information beyond the most recent observation alone.

The evaluation artifacts are included in [evaluation/](evaluation/). They support the dashboard's performance visualisations and regression checks against the original model predictions.

### Peak performance and limitations

The model does not reliably predict exceptional consumption events. On the held-out test set:

| Peak-detection metric | Result |
| --- | ---: |
| Actual peaks | 18 |
| Predicted peaks | 1 |
| Correctly detected peaks | 0 |
| Precision | 0.000 |
| Recall | 0.000 |
| F1 score | 0.000 |

The model tends to underestimate extreme usage and can overestimate low-consumption periods. It was trained using historical measurements of one building over approximately four and a half months, so performance in other buildings, seasons and locations has not been established.

EnergyLens is a forecasting demonstration and exploratory analytics tool. It is not designed for safety-critical peak alerts, equipment control, billing or guaranteed energy savings. It provides point forecasts rather than calibrated prediction intervals.

Although the test period was excluded from model fitting
and validation-based model selection, the initial
exploratory analysis included the full dataset.
Future research should restrict exploratory feature
selection to training data and evaluate the model
on an independently collected dataset.

## Technology stack

- **Python 3.13** — development and inference
- **pandas and NumPy** — time-series processing and numerical computation
- **scikit-learn** — regression modelling
- **joblib** — model serialization
- **Streamlit** — interactive dashboard
- **Plotly** — interactive charts
- **pytest** — automated testing

The runtime dependencies are declared in [requirements.txt](requirements.txt). Development and testing dependencies are listed separately in [requirements-dev.txt](requirements-dev.txt). The model metadata records the training-library versions.

## Run locally

Use Python 3.13 and run the commands from the EnergyLens project root. The trained model and evaluation files are included, so retraining is not necessary to run the application.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If `python` is not on PATH, invoke the installed Python 3.13 executable directly to create the environment. The remaining commands use the virtual environment's interpreter and do not require PowerShell script activation.

### macOS / Linux

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

The application has been verified locally on Windows; installation on other operating systems still requires verification.

Open the local address displayed by Streamlit, typically `http://localhost:8501`.

## Generate a forecast

1. Open the **Overview** page.
2. Select the included sample dataset or upload an hourly consumption CSV.
3. Check the data-validation results.
4. Select **Generate next-hour forecast**.
5. Inspect the forecast, historical context and consumption visualisations.

### CSV requirements

Your CSV must contain the following two columns:

| Column | Description |
| --- | --- |
| `date` | Timestamp for a completed hour, without a timezone offset |
| `Appliances` | Appliance energy consumption for that hour, in Wh |

Example excerpt (a complete upload needs at least 24 consecutive hourly observations):

```csv
date,Appliances
2026-01-01 00:00:00,320
2026-01-01 01:00:00,280
2026-01-01 02:00:00,310
```

Use consecutive timestamps aligned to full hours, unique timestamps, and non-negative numeric consumption values with no missing readings. The dashboard provides a downloadable template and input-validation guidance. A working sample is available at [data/sample_consumption.csv](data/sample_consumption.csv).

## Repository structure

```text
EnergyLens/
├── .streamlit/       # Streamlit configuration
├── assets/           # Dashboard styling
├── dashboard/        # Pages, components, navigation, state and caching
├── data/             # Sample history and test datasets
├── evaluation/       # Frozen predictions, metrics and integrity manifest
├── models/           # Trained model, feature names and metadata
├── scripts/          # Dependency, performance and predeployment checks
├── src/              # Validation, preprocessing, features, inference and analytics
├── tests/            # Automated backend and application tests
├── app.py            # Streamlit entry point
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

The application separates the user interface from forecasting and analytical logic. Shared public resources are cached, while uploaded-data analytics are cached within the user's session. SHA-256 integrity checks help detect unexpected changes to the bundled artifacts. Only load trusted, project-provided serialized model files.

## Testing and reproducibility

Install the development dependencies and run the automated test suite from the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

On macOS or Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

Tests cover preprocessing, feature construction, forecasting, analytics, model evaluation, integrity verification, caching, input edge cases and Streamlit application behaviour.

Run the local predeployment review:

```powershell
.\.venv\Scripts\python.exe -B -m scripts.predeployment_check
```

This checks the local project, dependencies, bundled assets, sample inference and frozen test metrics. It does not establish that a cloud deployment has succeeded.

## Dataset attribution and licensing

Candanedo, L. (2017). *Appliances Energy Prediction* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5VC8G>.

The original dataset is distributed under the [Creative Commons Attribution 4.0 International (CC BY 4.0) license](https://creativecommons.org/licenses/by/4.0/). Changes in this project include hourly aggregation, feature engineering, chronological splitting, and the creation of derived evaluation tables. Synthetic test fixtures are separate from the original dataset.

The original EnergyLens application code and associated
documentation are licensed under the [MIT License](LICENSE).

The original dataset and dataset-derived materials are
subject to CC BY 4.0 where applicable.

See [DATA_LICENSE.md](DATA_LICENSE.md) for dataset
attribution, modifications and licensing scope.

## Author

**Kagiso Morudu** — EnergyLens was developed as an applied data science and machine learning portfolio project, from exploratory analysis and regression experiments to an interactive application with verified model artifacts and automated tests.
