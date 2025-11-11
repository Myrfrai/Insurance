🩺💲 Individual Medical Costs(Streamlit App)

Simple Streamlit app to predict individual medical insurance costs using a trained pipeline.

## Requirements

1. Make sure the trained pipeline file is available next to the app:
   - pipeline.joblib

2. Install dependencies:
   pip install -r requirements.txt

3. Run the app:
   streamlit run app.py

4. In the web UI enter:
   - Age, Gender, BMI, Number of children, Smoker (yes/no), Region

The app computes additional features (age_cat, has_children, bmi_cat, smoker_bmi, sex_smoker) the same way as during training and returns the predicted charge.

## Notes

- The pipeline must include the preprocessing (ColumnTransformer / scaler / encoder) and the trained model.
- If you changed feature engineering or column names during training, ensure the app matches those changes.