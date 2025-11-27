import streamlit as st 
import numpy as np 
import pandas as pd 
import joblib 

# Lets load the joblib instances over here 
with open('pipeline.joblib','rb') as file:
    preprocess = joblib.load(file)

with open('model.joblib','rb') as file:
    model = joblib.load(file)

#Lets take input from the user 
st.title('HELP NGO Organization')
st.subheader('This application will help to identify the development category of the country using socio economic factors. Original data has been clustered using KMeans.')

# Lets take the inputs from user
gdpp = st.number_input('GDP: Enter the GDPP of a country. (GDP per population)')
income = st.number_input('INCOME: Enter income per person')
imports = st.number_input('IMPORTS: Imports of goods and services per capita. Given as percentage of the GDP per capita')
exports = st.number_input('EXPORTS: Exports of goods and services per capita. Given as percentage of the GDP per capita')
life_exp = st.number_input('LIFE EXPECTANCY: The average number of years a new born child would live if the current mortality patterns are to remain the same')
fert = st.number_input('FERTILITY: The number of children that would be born to each woman if the current age-fertility rates remain the same.')
health = st.number_input('HEALTH: Total health spending per capita. Given as percentage of GDP per capita')
child_mort = st.number_input('CHILD MORTALITY: Death of children under 5 years of age per 1000 live births')
inflation = st.number_input('INFLATION: The measurement of the annual growth rate of the Total GDP')

input_list = [child_mort,exports,health,imports,income,inflation,life_exp,fert,gdpp]

final_input_list = preprocess.transform([input_list])

if st.button('Predict'):
    prediction = model.predict(final_input_list)[0]
    if prediction == 0:
        st.success('Developing')
    elif prediction==1:
        st.success('Developed')
    else:
        st.error('Underdeveloped')