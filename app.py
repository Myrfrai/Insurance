import streamlit as st
from joblib import load
import pandas as pd

@st.cache_resource
def load_pipeline():
    pipeline = load('pipeline.joblib')
    return pipeline

pipeline = load_pipeline()

st.title("Predict Individual Medical Costs")
st.write("""Enter the new patient's details to determine charge.""")

age = st.number_input("Age", min_value=0, max_value=120, value=30)
gender = st.selectbox("Gender 🧔👩", ["male", "female"])
bmi = st.number_input("BMI ⚖️", min_value=10.0, max_value=50.0, value=25.0)
children = st.number_input("Number of Children 👶", min_value=0, max_value=10, value=0)
smoker = st.selectbox("Smoker Status 🚬", ["yes", "no"])
region = st.selectbox("Region 🏞️", ["northwest", "northeast", "southwest", "southeast"])

if st.button("Predict"):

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
    st.success(f"Predicted charge: {pred[0]:.2f}")

