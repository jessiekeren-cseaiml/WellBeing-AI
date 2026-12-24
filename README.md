# WellBeing AI
### AI-Powered Personal Health Monitoring and Lifestyle Recommendation System

**Developed by:** Epuri Jessie Keren  
**Registration Number:** 24BCA7896

## Overview
WellBeing AI is a machine-learning-based health monitoring system designed to analyze lifestyle and health-related parameters and predict health-risk categories.

The system uses a Random Forest Classifier to analyze user information and generate general lifestyle recommendations.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Dataset Features
- Age
- Height
- Weight
- BMI
- Sleep Hours
- Exercise Level
- Water Intake
- Smoking
- Alcohol Consumption

**Target Variable:** HealthRisk

## Machine Learning Algorithm
Random Forest Classifier

## Project Workflow
1. Dataset Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis
4. Feature Engineering and Encoding
5. Train-Test Splitting
6. Model Training
7. Model Evaluation
8. Health-Risk Prediction
9. Lifestyle Recommendation Generation

## Visualizations
The project generates:
- Health Risk Distribution
- Age Distribution
- Lifestyle Analysis
- Correlation Heatmap
- Health Parameter Analysis
- Confusion Matrix
- Feature Importance
- ROC Curve
- Model Performance

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python wellbeing_ai.py
```

Ensure `health_dataset.xlsx` is available in the project directory.

## Disclaimer
This is an educational machine learning project. Predictions are experimental and are not medical diagnoses or substitutes for professional healthcare advice.