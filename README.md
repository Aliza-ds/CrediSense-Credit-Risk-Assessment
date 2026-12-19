CrediSense — Intelligent Credit Risk Assessment System

An end-to-end Machine Learning based Credit Risk Assessment System built with Python, FastAPI, Scikit-learn, SHAP, and MongoDB.

Overview

CrediSense is an academic machine learning project designed to estimate loan default risk, explain model predictions, assess loan affordability, and simulate loan repayments.

The system combines Machine Learning, Explainable AI, financial calculations, and database management in one web-based application.

Key Features

- Credit Risk Prediction: Predicts loan default risk using a trained Machine Learning model.
- Explainable AI: Uses SHAP to explain the contribution of input features to model predictions.
- Affordability Analysis: Calculates disposable income and debt-to-income ratio.
- Loan Simulator: Calculates monthly EMI, total interest, and total repayment.
- Amortization Schedule: Displays monthly principal, interest, and remaining balance.
- Simulation History: Stores and retrieves loan simulations.
- Portfolio Management: Provides application statistics and portfolio summaries.
- REST API: Provides interactive API documentation through FastAPI Swagger UI.
- MongoDB Integration: Stores application and simulation records.

Technology Stack

Category| Technologies
Programming Language| Python
Backend| FastAPI, Uvicorn
Machine Learning| Scikit-learn
Data Processing| Pandas, NumPy
Explainable AI| SHAP
Model Serialization| Joblib
Database| MongoDB Atlas
Frontend| HTML, CSS, JavaScript
Development Tools| VS Code, Jupyter Notebook

Project Structure

Credit_Risk_Assessment/
│
├── app/
│   ├── main.py
│   └── database.py
│
├── data/
│   └── credit_risk_dataset.csv
│
├── frontend/
│   └── index.html
│
├── models/
│   ├── best_credit_risk_model.pkl
│   ├── feature_names.pkl
│   ├── feature_scaler.pkl
│   └── preprocessor.pkl
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── .gitignore
├── requirements.txt
└── README.md

Installation and Setup

1. Clone the Repository

git clone YOUR_GITHUB_REPOSITORY_URL
cd Credit_Risk_Assessment

2. Create a Virtual Environment

python -m venv .venv

Activate it on Windows:

.venv\Scripts\Activate.ps1

3. Install Dependencies

python -m pip install -r requirements.txt

4. Configure Environment Variables

Create a ".env" file in the project root:

MONGODB_URI=your_mongodb_connection_string
DATABASE_NAME=crediSenseDB

Never upload your actual ".env" file or database credentials to GitHub.

5. Run the Application

python -m uvicorn app.main:app --reload

6. Open the Application

Website:

http://127.0.0.1:8000/website

Swagger API Documentation:

http://127.0.0.1:8000/docs

API Endpoints

Method| Endpoint| Purpose
GET| "/"| API health check
GET| "/applications"| Retrieve applications
POST| "/applications"| Create an application
GET| "/applications/{application_id}"| Retrieve an application
PATCH| "/applications/{application_id}/status"| Update application status
GET| "/portfolio/stats"| Portfolio statistics
POST| "/predict"| Credit risk prediction
POST| "/explain"| SHAP explanation
POST| "/affordability"| Affordability analysis
POST| "/loan-simulator"| Loan simulation
GET| "/loan-simulations"| Simulation history
GET| "/loan-simulations/{simulation_id}"| Individual simulation

Machine Learning

The project evaluates multiple classification models, including:

- Logistic Regression
- Random Forest
- Gradient Boosting

The selected model is used for credit risk prediction.

Model evaluation considers accuracy, precision, recall, F1-score, and ROC-AUC.

Explainable AI

SHAP is integrated to help interpret model predictions by showing how input features contribute to the model output.

Disclaimer

CrediSense is an academic demonstration project. Predictions and affordability calculations are illustrative only and must not be treated as financial advice, actual credit approval, or a final lending decision.

Real lending decisions require verified information, appropriate regulatory compliance, and human review.

Author

Aliza Shehzadi

BS Information Technology

University of Layyah, Pakistan

---

Developed as an academic Machine Learning and Web Development project.