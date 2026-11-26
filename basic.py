import streamlit as st
import pandas as pd
import os
import pickle
import plotly.express as px

if not os.path.exists("best_model.pkl"):
    st.error("best_model.pkl not found. Please run the training script first.")
    st.stop()

df = pd.read_csv("facebook_ads.csv", encoding="ISO-8859-1")

model = pickle.load(open("best_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
results = pd.read_csv("model_results.csv")

df['Clicked Text'] = df['Clicked'].map({0: "No", 1:"Yes"})

st.sidebar.title("Facebook Ads Project")
page = st.sidebar.radio("Choose a page", ["Data", "Charts", "Models", "Predictions"])


if page == 'Data':
    st.title("The Data")
    st.write("Number of users:", len(df))
    st.write("Click rate:", round(df["Clicked"].mean()*100, 1), "%")
    st.dataframe(df.head(20))
    
if page == 'Charts':
    st.title("Charts")
    
    fig1 = px.pie(df, names="Clicked Text", title="Clicked or Not")
    st.plotly_chart(fig1) 
        
    column = st.selectbox("Choose a column", ["Time Spent on Site", "Salary"])   
    fig2 = px.histogram(df, x=column, color="Clicked Text", title=column + 'By Clicked')
    st.plotly_chart(fig2) 
    
    fig3 = px.scatter(df, x="Time Spent on Site", y="Salary", color="Clicked Text",
                      title="Time Spent on Site vs Salary")
    st.plotly_chart(fig3)
    
if page == "Predictions":
    st.title("Will the user click the ad?")
    
    time = st.slider("Time Spent on Site (mintues)", 0, 65, 35)
    salary = st.slider("Salary", 0, 100000, 55000)
    
    new_user = pd.DataFrame([[time, salary]], columns=["Time Spent on Site", "Salary"])
    
    new_user_scaled = scaler.transform(new_user)
    
    prediction = model.predict(new_user_scaled)[0]
    probability = model.predict_proba(new_user_scaled)[0][1]
    
    
    if prediction == 1:
        st.success("YES - this user will click the ad")
    else:
        st.error("NO - this user will not click the ad")
    st.write("Probability of click:", round(probability * 100, 1), "%")
    
    
    fig5 = px.scatter(df, x="Time Spent on Site", y="Salary", color="Clicked Text",
                      title = "where is the new user")
    fig5.add_scatter(x=[time], y=[salary], mode="markers", name='New User',
                     marker=dict(size=20, color="red", symbol="star"))
    st.plotly_chart(fig5) 