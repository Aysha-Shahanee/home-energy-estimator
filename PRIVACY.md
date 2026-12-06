# Privacy Notice

**Home Energy Estimator**

*Last updated: 6 December 2026*

## About this application

Home Energy Estimator is an independent educational machine learning project that estimates monthly household electricity consumption using household characteristics and appliance usage information.

The application uses a trained CatBoost regression model developed with the RECON-SL Sri Lankan residential electricity dataset.

## Information you provide

To generate an estimate, the application asks for information such as:

- Household characteristics, including home type, floor area and electricity service area.
- Appliance quantities and estimated daily operating hours.
- Other household and electricity-related characteristics relevant to the prediction.

The application does not require your name, email address, phone number or electricity account number.

Please do not enter personally identifying or sensitive information.

## How information is used

The information you enter is processed to estimate monthly electricity consumption and provide an explanation of the prediction.

The application does not use your submitted information to retrain the machine learning model.

## Storage and data handling

The application uses Streamlit Session State to manage information during your interaction with the website.

The application itself does not maintain a separate database of user submissions or intentionally write household inputs to permanent storage.

Session State may be cleared when your browser session is disconnected or reset. This does not necessarily delete records maintained by the hosting provider.

## Hosting and technical information

If hosted on Streamlit Community Cloud, the application runs on infrastructure hosted in the United States.

The hosting provider may process technical information, usage information and application logs in accordance with its own policies. The application operator cannot guarantee that submitted information is excluded from all provider logs or backups.

For further information, please refer to:

- [Streamlit Community Cloud](https://streamlit.io/cloud)
- [Snowflake Privacy Notice](https://www.snowflake.com/en/legal/privacy/privacy-policy/)

## Important limitations

Home Energy Estimator is an educational demonstration, not an official electricity billing service.

Predictions are approximate and should not be treated as actual meter readings or guaranteed electricity consumption.

The model was developed using historical RECON-SL data and may not generalize equally well to every household or location.

## Contact

For questions or concerns about this project, please use the contact information provided in the project's GitHub repository.

---

This notice may be updated if the application's functionality, hosting arrangements or data-handling practices change.