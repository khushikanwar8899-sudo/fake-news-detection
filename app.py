"""
Fake News Detection - Flask application.

This is the single, consolidated app entry point. Your original
project had two different draft versions of this file inside
app.ipynb - one with dead/broken code (calling undefined functions
at import time), the other working but duplicating the MySQL/SQLite
split. This version keeps only the working SQLite path, fixes the
broken code, and adds the requested features (history search/delete/
export, confidence handling for non-probabilistic models, logging,
flash messages, input validation).
"""

import csv
import io
import logging

import joblib
from flask import (
    Flask,
    Response,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)

from config import Config
from database import db
from ml.text_cleaning import clean_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    # ---------------------------------------------------
    # Load ML artifacts once at startup
    # ---------------------------------------------------
    try:
        model = joblib.load(Config.MODEL_PATH)
        vectorizer = joblib.load(Config.VECTORIZER_PATH)
        logger.info("Model and vectorizer loaded successfully.")
    except FileNotFoundError as e:
        logger.error("Could not load model artifacts: %s", e)
        raise RuntimeError(
            f"Missing model files. Expected them at:\n"
            f"  {Config.MODEL_PATH}\n  {Config.VECTORIZER_PATH}\n"
            "Run `python -m ml.train_model` first, or make sure "
            "models/fake_news_model.pkl and models/tfidf_vectorizer.pkl exist."
        ) from e

    db.init_db()

    # ---------------------------------------------------
    # Routes
    # ---------------------------------------------------

    @app.route("/")
    def home():
        return render_template("index.html")

    @app.route("/predict", methods=["POST"])
    def predict():
        news = request.form.get("news", "").strip()

        if not news:
            flash("Please enter some news text.", "warning")
            return redirect(url_for("home"))

        if len(news) < Config.MIN_NEWS_LENGTH:
            flash(
                f"Please enter at least {Config.MIN_NEWS_LENGTH} characters "
                "so the model has enough context.",
                "warning",
            )
            return redirect(url_for("home"))

        if len(news) > Config.MAX_NEWS_LENGTH:
            flash(
                f"Text is too long (max {Config.MAX_NEWS_LENGTH} characters).",
                "warning",
            )
            return redirect(url_for("home"))

        try:
            cleaned = clean_text(news)
            vector = vectorizer.transform([cleaned])
            prediction = model.predict(vector)[0]

            # Not every classifier exposes predict_proba (e.g. LinearSVC,
            # PassiveAggressiveClassifier). Fall back to decision_function
            # distance as a confidence proxy, or omit confidence entirely.
            if hasattr(model, "predict_proba"):
                probability = model.predict_proba(vector)
                confidence = round(max(probability[0]) * 100, 2)
            elif hasattr(model, "decision_function"):
                import math

                score = model.decision_function(vector)[0]
                confidence = round(100 / (1 + math.exp(-abs(score))), 2)
            else:
                confidence = None

            result = "REAL NEWS" if prediction == 1 else "FAKE NEWS"

            db.save_prediction(news, result, confidence or 0.0)

            logger.info("Prediction made: %s (confidence=%s)", result, confidence)

            return render_template(
                "result.html",
                prediction=result,
                confidence=confidence,
                news=news,
            )
        except Exception:
            logger.exception("Prediction failed")
            flash("Something went wrong while analyzing the text. Please try again.", "danger")
            return redirect(url_for("home"))

    @app.route("/history")
    def history():
        search = request.args.get("q", "").strip() or None
        history_data = db.get_history(search=search)
        stats = db.get_stats()
        return render_template(
            "history.html", history=history_data, stats=stats, search=search or ""
        )

    @app.route("/history/delete/<int:prediction_id>", methods=["POST"])
    def delete_history_item(prediction_id):
        deleted = db.delete_prediction(prediction_id)
        if deleted:
            flash("Entry deleted.", "success")
        else:
            flash("Entry not found.", "warning")
        return redirect(url_for("history"))

    @app.route("/history/export")
    def export_history():
        rows = db.get_history()

        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["ID", "News", "Prediction", "Confidence", "Created At"])
        for row in rows:
            writer.writerow(
                [row["id"], row["news"], row["prediction"], row["confidence"], row["created_at"]]
            )

        return Response(
            buffer.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=prediction_history.csv"},
        )

    @app.route("/about")
    def about():
        return render_template("about.html")

    @app.errorhandler(404)
    def not_found(e):
        return render_template("404.html"), 404

    @app.errorhandler(500)
    def server_error(e):
        logger.exception("Server error")
        return render_template("500.html"), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=Config.DEBUG, host="0.0.0.0", port=5000)
