from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import shap
import numpy as np

from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from app.database import (
    loan_applications,
    loan_simulations,
    initialize_database
)


# ==================================================
# 1. APPLICATION CONFIGURATION
# ==================================================

app = FastAPI(
    title="CrediSense - Credit Risk Assessment System",
    description=(
        "Machine Learning Based Credit Risk Assessment, "
        "Explainable AI, Financial Affordability, "
        "Loan Repayment Simulation and Portfolio Management"
    ),
    version="2.3"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend"


# ==================================================
# 2. LOAD MACHINE LEARNING MODEL
# ==================================================

model = joblib.load(
    MODEL_DIR / "best_credit_risk_model.pkl"
)

preprocessor = joblib.load(
    MODEL_DIR / "preprocessor.pkl"
)

scaler = joblib.load(
    MODEL_DIR / "feature_scaler.pkl"
)

feature_names = joblib.load(
    MODEL_DIR / "feature_names.pkl"
)

explainer = shap.TreeExplainer(model)


# ==================================================
# 3. MACHINE LEARNING FEATURES
# ==================================================

ML_FEATURES = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length"
]

NUMERICAL_COLUMNS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length"
]


# ==================================================
# 4. REQUEST MODELS
# ==================================================

class Applicant(BaseModel):

    person_age: int = Field(ge=18, le=100)

    person_income: float = Field(gt=0)

    person_home_ownership: str

    person_emp_length: float = Field(ge=0)

    loan_intent: str

    loan_grade: str

    loan_amnt: float = Field(gt=0)

    loan_int_rate: float = Field(gt=0)

    loan_percent_income: float = Field(
        gt=0,
        le=1
    )

    cb_person_default_on_file: str

    cb_person_cred_hist_length: float = Field(ge=0)


class LoanApplication(Applicant):

    applicant_name: str = Field(
        min_length=2,
        max_length=100
    )

    loan_term_months: int = Field(
        default=12,
        ge=1,
        le=360
    )


class StatusUpdate(BaseModel):

    status: str


class AffordabilityInput(BaseModel):

    monthly_income: float = Field(gt=0)

    existing_monthly_debt: float = Field(ge=0)

    monthly_living_expenses: float = Field(ge=0)

    proposed_monthly_installment: float = Field(ge=0)


# Loan repayment simulator input
class LoanSimulationInput(BaseModel):

    loan_amount: float = Field(
        gt=0,
        le=1000000000000
    )

    annual_interest_rate: float = Field(
        ge=0,
        le=100
    )

    loan_term_months: int = Field(
        ge=1,
        le=360
    )


# ==================================================
# 5. VALID APPLICATION STATUSES
# ==================================================

VALID_STATUSES = [
    "Pending",
    "Under Review",
    "Approved",
    "Rejected",
    "Active",
    "Fully Repaid",
    "Overdue",
    "Defaulted"
]


# ==================================================
# 6. PREPROCESS APPLICANT DATA
# ==================================================

def preprocess_applicant(applicant):

    data = pd.DataFrame([
        {
            feature: getattr(applicant, feature)
            for feature in ML_FEATURES
        }
    ])

    encoded = preprocessor.transform(data)

    numerical_indices = [
        list(feature_names).index(column)
        for column in NUMERICAL_COLUMNS
    ]

    processed = encoded.copy()

    processed[:, numerical_indices] = scaler.transform(
        encoded[:, numerical_indices]
    )

    return processed


# ==================================================
# 7. MACHINE LEARNING PREDICTION
# ==================================================

def get_prediction(processed):

    prediction = int(
        model.predict(processed)[0]
    )

    probability = float(
        model.predict_proba(processed)[0][1]
    )

    return prediction, probability


def get_risk_category(prediction):

    return (
        "Higher Predicted Risk"
        if prediction == 1
        else "Lower Predicted Risk"
    )


# ==================================================
# 8. DATABASE STARTUP
# ==================================================

@app.on_event("startup")
def startup_event():

    initialize_database()


# ==================================================
# 9. HOME ROUTE
# ==================================================

@app.get("/")
def home():

    return {
        "message": "CrediSense API is running!",
        "version": "2.3",
        "database": "MongoDB Atlas",
        "features": [
            "Credit Risk Prediction",
            "Explainable AI",
            "Financial Affordability Analysis",
            "Loan Repayment Simulator",
            "Loan Simulation History",
            "Loan Applications",
            "Loan Portfolio Management",
            "Portfolio Statistics"
        ]
    }


# ==================================================
# 10. FRONTEND ROUTE
# ==================================================

@app.get("/website", response_class=FileResponse)
def website():

    return FileResponse(
        FRONTEND_DIR / "index.html"
    )


# ==================================================
# 11. CREDIT RISK PREDICTION
# ==================================================

@app.post("/predict")
def predict(applicant: Applicant):

    try:

        processed = preprocess_applicant(applicant)

        prediction, probability = get_prediction(
            processed
        )

        return {

            "prediction": prediction,

            "default_probability": round(
                probability * 100,
                2
            ),

            "risk_category": get_risk_category(
                prediction
            ),

            "notice": (
                "This is an ML prediction only. "
                "It is not a final lending decision."
            )

        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Prediction could not be completed."
        )


# ==================================================
# 12. FINANCIAL AFFORDABILITY ANALYSIS
# ==================================================

@app.post("/affordability")
def calculate_affordability(
    data: AffordabilityInput
):

    try:

        monthly_income = data.monthly_income

        existing_debt = data.existing_monthly_debt

        living_expenses = data.monthly_living_expenses

        proposed_installment = (
            data.proposed_monthly_installment
        )

        disposable_before_loan = (
            monthly_income
            - existing_debt
            - living_expenses
        )

        disposable_after_loan = (
            disposable_before_loan
            - proposed_installment
        )

        total_monthly_debt = (
            existing_debt
            + proposed_installment
        )

        dti_ratio = (
            total_monthly_debt / monthly_income
        ) * 100

        remaining_income_ratio = (
            disposable_after_loan / monthly_income
        ) * 100

        if (
            disposable_after_loan >= monthly_income * 0.20
            and dti_ratio <= 40
        ):

            assessment = "Potentially Affordable"

        elif disposable_after_loan >= 0:

            assessment = "Needs Further Review"

        else:

            assessment = "Insufficient Monthly Surplus"

        return {

            "monthly_income": round(
                monthly_income,
                2
            ),

            "existing_monthly_debt": round(
                existing_debt,
                2
            ),

            "monthly_living_expenses": round(
                living_expenses,
                2
            ),

            "proposed_monthly_installment": round(
                proposed_installment,
                2
            ),

            "disposable_income_before_loan": round(
                disposable_before_loan,
                2
            ),

            "disposable_income_after_loan": round(
                disposable_after_loan,
                2
            ),

            "total_monthly_debt_after_loan": round(
                total_monthly_debt,
                2
            ),

            "debt_to_income_ratio_percent": round(
                dti_ratio,
                2
            ),

            "remaining_income_percent": round(
                remaining_income_ratio,
                2
            ),

            "affordability_assessment": assessment,

            "notice": (
                "This is an illustrative financial screening "
                "calculation, not a credit approval or "
                "lending decision. Actual affordability "
                "requires human review and verified information."
            )

        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Affordability calculation failed."
        )


# ==================================================
# 13. LOAN REPAYMENT SIMULATOR
# ==================================================

@app.post("/loan-simulator", status_code=201)
def loan_repayment_simulator(
    data: LoanSimulationInput
):

    try:

        principal = float(data.loan_amount)

        annual_rate = float(
            data.annual_interest_rate
        )

        months = data.loan_term_months

        monthly_rate = (
            annual_rate / 100 / 12
        )

        # EMI calculation

        if monthly_rate == 0:

            emi = principal / months

        else:

            factor = (1 + monthly_rate) ** months

            emi = (
                principal
                * monthly_rate
                * factor
                / (factor - 1)
            )

        # Generate amortization schedule

        balance = principal

        schedule = []

        total_interest = 0.0

        total_paid = 0.0

        for month in range(1, months + 1):

            interest_payment = (
                balance * monthly_rate
            )

            principal_payment = (
                emi - interest_payment
            )

            # Adjust final installment to clear
            # the remaining balance exactly.

            if month == months:

                principal_payment = balance

                payment = (
                    principal_payment
                    + interest_payment
                )

            else:

                payment = emi

            balance = max(
                0.0,
                balance - principal_payment
            )

            total_interest += interest_payment

            total_paid += payment

            schedule.append({

                "month": month,

                "monthly_payment": round(
                    payment,
                    2
                ),

                "principal_payment": round(
                    principal_payment,
                    2
                ),

                "interest_payment": round(
                    interest_payment,
                    2
                ),

                "remaining_balance": round(
                    balance,
                    2
                )

            })

        # Simulation identifiers and timestamp

        simulation_id = (
            "SIM-" + uuid4().hex[:10].upper()
        )

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        # Save simulation in MongoDB

        simulation_record = {

            "simulation_id": simulation_id,

            "loan_amount": round(
                principal,
                2
            ),

            "annual_interest_rate": annual_rate,

            "loan_term_months": months,

            "monthly_emi": round(
                emi,
                2
            ),

            "total_interest": round(
                total_interest,
                2
            ),

            "total_repayment": round(
                total_paid,
                2
            ),

            "amortization_schedule": schedule,

            "created_at": created_at

        }

        loan_simulations.insert_one(
            simulation_record
        )

        return {

            "message": (
                "Loan repayment simulation completed "
                "and saved successfully."
            ),

            "simulation_id": simulation_id,

            "loan_amount": round(
                principal,
                2
            ),

            "annual_interest_rate_percent": annual_rate,

            "loan_term_months": months,

            "monthly_interest_rate_percent": round(
                monthly_rate * 100,
                6
            ),

            "monthly_emi": round(
                emi,
                2
            ),

            "total_interest": round(
                total_interest,
                2
            ),

            "total_repayment": round(
                total_paid,
                2
            ),

            "amortization_schedule": schedule,

            "notice": (
                "Educational estimate only. "
                "Actual lender calculations may differ due "
                "to fees, taxes, payment dates and other terms. "
                "The entered amount and results use the same currency."
            )

        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Loan repayment simulation failed."
        )


# ==================================================
# 14. GET LOAN SIMULATION HISTORY
# ==================================================

@app.get("/loan-simulations")
def get_loan_simulations():

    try:

        records = list(
            loan_simulations.find(
                {},
                {
                    "_id": 0
                }
            ).sort(
                "created_at",
                -1
            )
        )

        return {

            "total_simulations": len(records),

            "simulations": records

        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve simulation history."
        )


# ==================================================
# 15. GET SIMULATION BY ID
# ==================================================

@app.get("/loan-simulations/{simulation_id}")
def get_simulation(simulation_id: str):

    record = loan_simulations.find_one(
        {
            "simulation_id": simulation_id
        },
        {
            "_id": 0
        }
    )

    if not record:

        raise HTTPException(
            status_code=404,
            detail="Simulation not found."
        )

    return record


# ==================================================
# 16. CREATE LOAN APPLICATION
# ==================================================

@app.post("/applications", status_code=201)
def create_application(application: LoanApplication):

    try:

        processed = preprocess_applicant(application)

        prediction, probability = get_prediction(
            processed
        )

        now = datetime.now(
            timezone.utc
        ).isoformat()

        application_id = (
            "CR-" + uuid4().hex[:8].upper()
        )

        applicant_data = {
            feature: getattr(application, feature)
            for feature in ML_FEATURES
        }

        record = {

            "application_id": application_id,

            "applicant_name": application.applicant_name,

            "applicant_data": applicant_data,

            "requested_amount": application.loan_amnt,

            "approved_amount": 0,

            "loan_term_months": application.loan_term_months,

            "interest_rate": application.loan_int_rate,

            "prediction": prediction,

            "default_probability": round(
                probability * 100,
                2
            ),

            "risk_category": get_risk_category(
                prediction
            ),

            "status": "Pending",

            "total_repaid": 0,

            "outstanding_balance": 0,

            "payment_history": [],

            "application_date": now,

            "updated_at": now
        }

        loan_applications.insert_one(record)

        return {

            "message": "Loan application saved successfully!",

            "application_id": application_id,

            "applicant_name": application.applicant_name,

            "prediction": prediction,

            "default_probability": round(
                probability * 100,
                2
            ),

            "risk_category": record["risk_category"],

            "status": "Pending",

            "notice": (
                "ML prediction is not a final lending decision. "
                "Human review is required."
            )

        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Could not save loan application."
        )


# ==================================================
# 17. GET ALL LOAN APPLICATIONS
# ==================================================

@app.get("/applications")
def get_applications():

    try:

        records = list(
            loan_applications.find(
                {},
                {"_id": 0}
            ).sort(
                "application_date",
                -1
            )
        )

        return {

            "total_applications": len(records),

            "applications": records

        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Could not retrieve applications."
        )


# ==================================================
# 18. GET APPLICATION BY ID
# ==================================================

@app.get("/applications/{application_id}")
def get_application(application_id: str):

    record = loan_applications.find_one(
        {
            "application_id": application_id
        },
        {
            "_id": 0
        }
    )

    if not record:

        raise HTTPException(
            status_code=404,
            detail="Application not found."
        )

    return record


# ==================================================
# 19. UPDATE APPLICATION STATUS
# ==================================================

@app.patch("/applications/{application_id}/status")
def update_application_status(
    application_id: str,
    update: StatusUpdate
):

    new_status = update.status.strip()

    if new_status not in VALID_STATUSES:

        raise HTTPException(
            status_code=400,
            detail={
                "message": "Invalid application status.",
                "allowed_statuses": VALID_STATUSES
            }
        )

    existing = loan_applications.find_one(
        {
            "application_id": application_id
        }
    )

    if not existing:

        raise HTTPException(
            status_code=404,
            detail="Application not found."
        )

    if (
        new_status == "Active"
        and existing.get("approved_amount", 0) <= 0
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "An approved amount must be recorded "
                "before activating a loan."
            )
        )

    now = datetime.now(
        timezone.utc
    ).isoformat()

    loan_applications.update_one(

        {
            "application_id": application_id
        },

        {
            "$set": {
                "status": new_status,
                "updated_at": now
            }
        }

    )

    return {

        "message": "Application status updated successfully.",

        "application_id": application_id,

        "previous_status": existing.get("status"),

        "new_status": new_status,

        "updated_at": now

    }


# ==================================================
# 20. LOAN PORTFOLIO STATISTICS
# ==================================================

@app.get("/portfolio/stats")
def portfolio_stats():

    try:

        records = list(
            loan_applications.find(
                {},
                {
                    "_id": 0,
                    "status": 1,
                    "requested_amount": 1,
                    "approved_amount": 1,
                    "outstanding_balance": 1
                }
            )
        )

        total = len(records)

        status_counts = {
            status: 0
            for status in VALID_STATUSES
        }

        total_requested = 0

        total_approved = 0

        total_outstanding = 0

        for record in records:

            status = record.get(
                "status",
                "Pending"
            )

            if status in status_counts:

                status_counts[status] += 1

            total_requested += record.get(
                "requested_amount",
                0
            )

            total_approved += record.get(
                "approved_amount",
                0
            )

            total_outstanding += record.get(
                "outstanding_balance",
                0
            )

        return {

            "total_applications": total,

            "status_counts": status_counts,

            "total_requested_amount": round(
                total_requested,
                2
            ),

            "total_approved_amount": round(
                total_approved,
                2
            ),

            "total_outstanding_balance": round(
                total_outstanding,
                2
            )

        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Could not calculate portfolio statistics."
        )


# ==================================================
# 21. SHAP EXPLAINABLE AI
# ==================================================

@app.post("/explain")
def explain(applicant: Applicant):

    try:

        processed = preprocess_applicant(
            applicant
        )

        shap_values = explainer.shap_values(
            processed
        )

        if isinstance(shap_values, list):

            values = np.asarray(
                shap_values[1]
            )[0]

        else:

            values = np.asarray(
                shap_values
            )

            if values.ndim == 3:

                values = values[0, :, 1]

            else:

                values = values.reshape(-1)

        contributions = [

            {
                "feature": str(feature_names[i]),

                "impact": round(
                    float(values[i]),
                    6
                )

            }

            for i in range(len(feature_names))

        ]

        contributions.sort(
            key=lambda item: abs(item["impact"]),
            reverse=True
        )

        return {

            "explanation": contributions[:10],

            "message": (
                "Features are ranked by absolute SHAP contribution. "
                "Positive values push model output upward; "
                "negative values push it downward. "
                "These are model-output contributions, "
                "not percentage-point probability changes."
            )

        }

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="SHAP explanation could not be generated."
        )