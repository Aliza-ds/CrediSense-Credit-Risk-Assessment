import os
from pymongo import MongoClient, ASCENDING
from dotenv import load_dotenv

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "crediSenseDB")

if not MONGODB_URI:
    raise ValueError("MONGODB_URI is missing from .env file")

client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)

database = client[DATABASE_NAME]

loan_applications = database["loan_applications"]
loan_simulations = database["loan_simulations"]


def initialize_database():
    client.admin.command("ping")

    loan_applications.create_index(
        [("application_id", ASCENDING)],
        unique=True
    )

    loan_applications.create_index(
        [("status", ASCENDING)]
    )

    loan_simulations.create_index(
        [("simulation_id", ASCENDING)],
        unique=True
    )

    loan_simulations.create_index(
        [("created_at", ASCENDING)]
    )

    print("MongoDB Atlas connected successfully!")
    print(f"Database: {DATABASE_NAME}")
    print("Collections are ready.")