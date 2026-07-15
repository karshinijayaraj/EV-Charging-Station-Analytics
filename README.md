# EV-Charging-Station-Analytics
⚡ EV Charging Station Analytics

A Machine Learning-powered analytics dashboard that predicts EV charging station wait times and station availability status using Regression and Classification models. Built with Python, Scikit-learn, and Streamlit, this project helps users make informed charging decisions through real-time predictions and interactive visualizations.

🚀 Features
⏱️ Predict estimated charging station wait time (Regression)
🔋 Predict station status (Available / Busy / Offline)
📊 Interactive Streamlit dashboard
📈 Feature Importance Analysis
🔥 Correlation Heatmap Visualization
🎯 Live Prediction Interface
📉 Model Performance Metrics
🧹 Data Preprocessing & Feature Engineering


🛠️ Technologies Used
Python
Streamlit
Scikit-learn
Pandas
NumPy
Matplotlib
Seaborn
Joblib


📊 Dataset Information
50,000 EV Charging Records
Charging station operational data
Traffic congestion information
Weather conditions
Charging port availability
Utilization statistics
Time-based features

🤖 Machine Learning Models


Regression Model
Objective: Predict Estimated Wait Time (minutes)
Algorithm: Random Forest Regressor
R² Score: 0.8724
MAE: 4.21 Minutes


Classification Model
Objective: Predict Station Status
Algorithm: Random Forest Classifier
Accuracy: 93.18%
Precision (Macro Avg): 0.93


📈 Dashboard Components
1. Live Prediction
Users can input:
Power Output (kW)
Total Ports
Available Ports
Occupied Ports
Utilization Rate
Temperature
Traffic Congestion
Peak Hour Status
Day & Month Information


2. Feature Importance Analysis
Visualizes which factors most influence:
Wait Time Prediction
Station Status Prediction


3. Correlation Heatmap
Displays relationships between charging station variables and operational metrics.

4. Model Performance Evaluation
Tracks:
R² Score
MAE
Accuracy
Precision

🎯 Real-World Applications
Smart EV Charging Networks
Intelligent Transportation Systems
Smart City Infrastructure
Fleet Management Solutions
Charging Station Planning
EV User Experience Optimization


📌 Project Workflow
Data Collection
Data Cleaning & Preprocessing
Feature Engineering
Exploratory Data Analysis
Model Training
Model Evaluation
Dashboard Development
Real-Time Prediction Deployment


🌟 Key Highlights
Dual Machine Learning Models (Regression + Classification)
Interactive Streamlit Dashboard
Data-Driven Decision Support
Explainable AI with Feature Importance
Real-Time EV Charging Analytics
Scalable for Smart Mobility Solutions
