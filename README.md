# Home Energy Estimator

**Household Electricity Consumption Estimation Using CatBoost Regression**

Home Energy Estimator is an interactive machine learning application that estimates monthly household electricity consumption in Sri Lanka without requiring previous electricity bills.

Developed using the RECON-SL dataset, the project combines household characteristics, appliance ownership and usage patterns to produce electricity consumption estimates and understandable explanations.

The application is built with **Python, CatBoost and Streamlit**.

## Features

- Estimate monthly household electricity consumption in kWh.
- Enter household characteristics, dwelling information and electricity service area.
- Specify appliance quantities and average daily usage hours.
- Estimate consumption without providing historical electricity bills.
- Explore the main factors influencing each prediction through SHAP-based explanations.
- Use an interactive web interface designed for household users.

## Dataset

The project uses the **Residential Electricity Consumption Dataset for Sri Lanka (RECON-SL)**, obtained from Zenodo.

RECON-SL combines electricity consumption measurements with longitudinal household survey information, including household characteristics, appliance ownership and usage.

The dataset was developed by **LIRNEasia**, in partnership with **Lanka Electricity Company (LECO)**, with support from the **Lacuna Fund**.

**Dataset references:**

- [RECON-SL dataset on Zenodo](https://zenodo.org/records/15023048)
- [Dataset DOI: 10.21227/n1dk-q860](https://doi.org/10.21227/n1dk-q860)
- [Dataset descriptor — Algama et al. (2026)](https://arxiv.org/abs/2609.28783)
- [Dataset licence — Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)

The original dataset is credited to its authors and providers. This application is an independent educational project and is not affiliated with or endorsed by those organizations.

The project derives monthly household features from the original electricity and survey records. Raw household-level datasets are not included in this repository.

## Machine Learning Approach

**Task:** Regression — estimate monthly household electricity consumption.

**Algorithm:** CatBoost Regressor.

**Input features:** 32 household, dwelling, time, location and appliance-related features.

**Target:** Monthly electricity consumption, expressed as provisional kWh.

The preprocessing pipeline combines electricity consumption measurements with the most recent eligible household survey information preceding each target month. Appliance information is converted into numerical features for model training.

The application converts user-entered average daily usage into weekly appliance-hours using:

`Weekly appliance-hours = Quantity × Daily hours per appliance × 7`

The model does not require previous electricity consumption readings as prediction inputs.

### Model Evaluation

The selected CatBoost model achieved the following results on the September historical validation cohort:

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 46.36 kWh |
| Root Mean Squared Error (RMSE) | 88.94 kWh |
| R² score | 0.572 |
| Grouped cross-validation mean MAE | 54.90 kWh |

These figures describe historical evaluation performance, not a guaranteed error for every household.

## Project Structure

```text
home-energy-estimator/
├── .streamlit/
│   └── config.toml
├── outputs/
│   └── recon_no_history_optimization/
│       ├── inference_schema.json
│       └── selected_no_history_catboost.joblib
├── .gitignore
├── PRIVACY.md
├── README.md
├── requirements.txt
└── streamlit_app.py
```

## Installation and Local Usage

**Requirements:** Python 3.11 and Git.

### 1. Clone the repository

```bash
git clone https://github.com/Aysha-Shahanee/home-energy-estimator.git
cd home-energy-estimator
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run streamlit_app.py
```

Open the local URL displayed in your terminal, usually `http://localhost:8501`.

The repository contains the trained CatBoost model and inference schema required for prediction. Keep both files in their existing directory structure.

Only load serialized model files from trusted sources.

## How to Use the Application

1. Select the month for which you want to estimate electricity consumption.
2. Enter your household and dwelling information.
3. Select the appropriate supported electricity service area.
4. Enter the number of appliances and their typical daily operating hours.
5. Generate your estimated monthly electricity consumption.
6. Review the estimate and the explanation of the main contributing inputs.

Usage hours are entered as average hours **per appliance**, not combined hours across all appliances of the same type.

## Model Explainability

The application uses SHAP values to interpret individual CatBoost predictions.

These explanations indicate which input features increase or decrease the model's estimate relative to its reference prediction.

SHAP contributions describe statistical model behavior. They should not be interpreted as direct measurements of an appliance's electricity usage or as proof of energy savings.

## Limitations

- The model was trained on historical RECON-SL household records and has not been prospectively validated on current users.
- Its input schema recognizes 23 LECO service-area categories represented in the development data. The training sample should not be treated as nationally representative.
- The model was trained on a cohort with eligible previous-month readings, although previous bills are not used as prediction inputs.
- Predictions may be less reliable for unusually high- or low-consumption households.
- Actual electricity consumption depends on appliance efficiency, household behavior, weather and other factors not fully captured by the model.
- The source documentation contains inconsistent energy-unit terminology; estimated monthly consumption is presented in provisional kWh.

This application is intended for educational and exploratory purposes, not official electricity billing or financial decision-making.

## Privacy

Users do not need to provide their name, electricity account number or contact details to obtain an estimate.

For information about input processing and hosting, see [Privacy Notice](PRIVACY.md).

## Technology Stack

- **Python** — Data processing and application development
- **CatBoost** — Gradient-boosted regression model
- **Streamlit** — Interactive web application
- **pandas and NumPy** — Data processing and numerical operations
- **SHAP through CatBoost** — Model prediction explanations

## Acknowledgements

The project acknowledges LIRNEasia, LECO, the Lacuna Fund and the RECON-SL dataset contributors for making the underlying research dataset available.

RECON-SL source material is distributed under the Creative Commons Attribution 4.0 licence. The household and appliance features used by this estimator were derived for this independent academic project.
