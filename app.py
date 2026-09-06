import streamlit as st
from joblib import load
import pandas as pd
from pathlib import Path


st.set_page_config(
    page_title="Medical Insurance Cost Predictor",
    page_icon=":hospital:",
    layout="centered"
)

PIPELINE_PATH = Path(__file__).with_name('pipeline.joblib')

@st.cache_resource
def load_pipeline():
    return load(PIPELINE_PATH)

pipeline = load_pipeline()

st.title("Medical Insurance Cost Predictor")
st.write("Enter patient details to estimate the individual insurance charge.")

with st.sidebar:
    st.header("Model information")
    st.caption("The application uses the trained Random Forest pipeline.")
    st.metric("Test R2", "0.88")
    st.metric("Test RMSE", "3,805")
    st.caption("The model includes preprocessing and engineered features.")

age = st.number_input("Age", min_value=18, max_value=100, value=30)
gender = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI", min_value=10.0, max_value=50.0, value=25.0, step=0.1)
children = st.number_input("Number of children", min_value=0, max_value=10, value=0)
smoker = st.selectbox("Smoking status", ["yes", "no"])
region = st.selectbox("Region", ["northwest", "northeast", "southwest", "southeast"])

if st.button("Predict insurance cost", type="primary", use_container_width=True):

    input_df = pd.DataFrame([{
        'age': age,
        'sex': gender,
        'bmi': bmi,
        'children': children,
        'smoker': smoker,
        'region': region
    }])

    age_cat = pd.cut(input_df['age'],
                     bins=[17, 29, 44, 59, 100],
                     labels=['young', 'middle', 'mature', 'senior'])
    age_cat = age_cat.fillna('young') 
    input_df['age_cat'] = age_cat.astype(str)

    input_df['has_children'] = (input_df['children'] > 0).astype(int)

    bmi_cat = pd.cut(input_df['bmi'],
                     bins=[0, 18.5, 25, 30, 100],
                     labels=['underweight', 'normal', 'overweight', 'obese'])
    input_df['bmi_cat'] = bmi_cat.fillna('normal').astype(str)

    input_df['smoker_bmi'] = input_df['smoker'].map({'yes': 1, 'no': 0}) * input_df['bmi']
    input_df['sex_smoker'] = input_df['sex'] + '_' + input_df['smoker']

    pred = pipeline.predict(input_df)
    st.success(f"Estimated insurance charge: ${pred[0]:,.2f}")

