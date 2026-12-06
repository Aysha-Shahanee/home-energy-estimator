# RECON-SL Home Electricity Estimate

A Streamlit research prototype that estimates monthly household electricity use from household characteristics and appliance use in Sri Lanka. Enter a target month and household details to see an approximate estimate and the inputs that influenced it.

## Dataset and attribution

This project uses the **Residential Electricity Consumption Dataset for Sri Lanka (RECON-SL)**, released in 2025 by **LIRNEasia** in partnership with **Lanka Electricity Company (LECO)** and supported by the **Lacuna Fund**. Cite the dataset by its DOI and the accompanying descriptor by Chanuka Algama and colleagues. [Dataset DOI 10.21227/n1dk-q860](https://doi.org/10.21227/n1dk-q860) ? [Dataset descriptor, Algama et al. (2026)](https://arxiv.org/abs/2609.28783) ? [Publisher acknowledgement](https://lirneasia.net/2026/10/recon-sl-dataset/) ? [Dataset licence, CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

This project combined historical monthly consumption records with household survey information, derived appliance-use features, and trained a CatBoost regressor. The dataset licence describes the published source material. See [release validation](RELEASE_VALIDATION.md) for the contents and boundaries of this project bundle.

## Method and limitations

- The no-history model uses 32 features, including the target month, dwelling and household characteristics, meter and service-area categories, appliance counts and estimated usage. The form converts typical daily hours per appliance into weekly item-hours by multiplying by seven and by the number of appliances. CatBoost's SHAP values explain how inputs contributed to the model's estimate.
- The shipped schema supports **23 LECO service-area categories** represented in the development data. These are categories within LECO's service area, not a nationwide sampling frame. The source paper describes a LECO sample concentrated along Sri Lanka's western coast. Performance outside the supported areas or on current households has not been established. [Dataset sampling and use limitations](https://arxiv.org/html/2609.28783v1)
- The training cohort had eligible prior-month readings even though the predictor uses no previous bill as an input. Estimates use provisional kWh units. Actual use may differ substantially. Feature contributions show model associations and do not establish potential savings from changing an appliance.

## Run locally

Use Python 3.11. Create and activate a virtual environment in the release folder, then run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_home_energy_color_only.py
```

Keep the model and inference schema under `outputs/recon_no_history_optimization/`. The app resolves both paths relative to the entrypoint. Only load joblib artifacts from a trusted source.

## Deployment handoff

Once the outstanding publication checks are resolved, use `streamlit_home_energy_color_only.py` at the repository root and select **Python 3.11** in Community Cloud's advanced settings. The root dependency file and Streamlit configuration are included. [Streamlit file organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) ? [Python version settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy#optional-configure-secrets-and-python-version)

The model, schema and hosted handling of submitted inputs remain subject to the local publication review. [Privacy notice](PRIVACY.md)
