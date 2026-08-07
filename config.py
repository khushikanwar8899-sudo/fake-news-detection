"""
Central application configuration.

All values are read from environment variables (see .env.example) so
no secrets or machine-specific paths are ever hardcoded in source code.
"""

import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    # Flask
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "dev-key-change-me")
    DEBUG = os.environ.get("FLASK_DEBUG", "False").lower() == "true"

    # ML artifacts
    MODEL_PATH = os.path.join(
        BASE_DIR, os.environ.get("MODEL_PATH", "models/fake_news_model.pkl")
    )
    VECTORIZER_PATH = os.path.join(
        BASE_DIR, os.environ.get("VECTORIZER_PATH", "models/tfidf_vectorizer.pkl")
    )

    # Database
    DATABASE_PATH = os.path.join(
        BASE_DIR, os.environ.get("DATABASE_PATH", "database/predictions.db")
    )

    # Input validation
    MIN_NEWS_LENGTH = 30
    MAX_NEWS_LENGTH = 20000
