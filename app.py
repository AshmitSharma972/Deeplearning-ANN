import streamlit as st
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model('model.h5')

# Load gender encoder
with open('label_gender.pkl', 'rb') as file:
    label_encoder_gender = pickle.load(file)

# Load geography encoder
with open('Onehot_geo.pkl', 'rb') as file:
    onehot_encoder_geo = pickle.load(file)

# Load scaler
with open('Scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)


# Streamlit app
st.title("Customer Churn Prediction")


# User input
geography = st.selectbox(
    'Geography',
    onehot_encoder_geo.categories_[0]
)

gender = st.selectbox(
    'Gender',
    label_encoder_gender.classes_
)

age = st.slider(
    'Age',
    18,
    92
)

balance = st.number_input(
    'Balance',
    value=0.0
)

credit_score = st.number_input(
    'Credit Score',
    value=600
)

estimated_salary = st.number_input(
    'Estimated Salary',
    value=50000.0
)

tenure = st.slider(
    'Tenure',
    0,
    10
)

num_of_products = st.slider(
    'Number of Products',
    1,
    4
)

has_cr_card = st.selectbox(
    'Has Credit Card',
    [0, 1]
)

is_active_member = st.selectbox(
    'Is Active Member',
    [0, 1]
)


# Create input DataFrame
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})


# One-hot encode Geography
geo_encoded = onehot_encoder_geo.transform(
    [[geography]]
).toarray()

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(['Geography'])
)


# Combine numerical/categorical data with geography
input_data = pd.concat(
    [
        input_data.reset_index(drop=True),
        geo_encoded_df.reset_index(drop=True)
    ],
    axis=1
)


# Check feature order
input_data = input_data[scaler.feature_names_in_]


# Scale input
input_data_scaled = scaler.transform(input_data)


# Predict churn
prediction = model.predict(input_data_scaled)

prediction_proba = prediction[0][0]


# Display result
st.write("Churn Probability:", prediction_proba)

if prediction_proba > 0.5:
    st.error("Customer is likely to churn.")
else:
    st.success("Customer is unlikely to churn.")