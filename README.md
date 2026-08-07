# Fake News Detection

A Flask + scikit-learn web app that estimates whether a submitted news
article is real or fake, with prediction history, search, CSV export,
and dark mode.

## What changed from your original project

- **Standardized on SQLite.** The original project had two conflicting
  storage approaches: an unfinished MySQL user-auth system
  (`database.ipynb`, with a plaintext DB password hardcoded in the
  notebook - **rotate that password**, since it was exposed) and a
  working SQLite prediction store (used by the real `app.ipynb` flow).
  There were no login templates and nothing wired the MySQL auth into
  the app, so it's dropped. Say the word if you want real user accounts
  added back on top of this - it's a clean addition now.
- **One `clean_text()` function**, not three slightly different ones.
  `ml/text_cleaning.py` is now the single source of truth, imported by
  both training and the live app, so vocabulary always matches between
  training and inference.
- **Removed dead code**: the first draft of `app.ipynb` called
  `get_prediction_history()`, `get_user_history(user_id)`, etc. at
  import time with undefined variables - that would crash immediately.
- **Added the missing templates.** `index.html`, `result.html`,
  `history.html`, `about.html` didn't exist in your upload even though
  `script.js`/`style.css` referenced them - built with Bootstrap 5 to
  match your existing color/gradient/spinner design.
- **`fake_news.db` was actually a MySQL `CREATE TABLE` text dump**, not
  a real SQLite file - dropped. The real data lives in `predictions.db`
  (included, copied as-is).
- Added: confidence display for any model type (falls back gracefully
  for classifiers like LinearSVC that don't expose `predict_proba`),
  history search, delete, CSV export, dark mode (persisted), toast
  notifications, input length validation (client- and server-side),
  structured logging, flash messages, custom 404/500 pages.

## Project structure

```
fake_news_detection/
├── app.py                  # Flask app (routes, request handling)
├── config.py                # Env-driven configuration
├── ml/
│   ├── text_cleaning.py    # Single canonical text-cleaning function
│   └── train_model.py      # Retrain + compare models, save the best
├── database/
│   ├── db.py                # SQLite data access (parameterized queries)
│   └── predictions.db       # Your existing prediction history
├── models/
│   ├── fake_news_model.pkl        # Your trained model (included, ready to use)
│   └── tfidf_vectorizer.pkl       # Matching vectorizer
├── templates/                # Jinja2 templates (newly built)
├── static/css/style.css      # Your original styles, cleaned + dark mode
├── static/js/script.js       # Your original JS, de-duplicated + toasts
├── tests/test_app.py         # Smoke tests
├── data/                     # Put Fake.csv/True.csv here to retrain
├── requirements.txt
├── .env.example
└── Procfile                  # For Render/Railway
```

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env            # then edit FLASK_SECRET_KEY

python app.py                   # http://127.0.0.1:5000
```

The included `models/*.pkl` files mean the app works immediately -
no retraining needed. First run will download NLTK stopwords
automatically (needs internet once).

## Retraining the model

Only needed if you want to compare algorithms or retrain on new data.

1. Put `Fake.csv` and `True.csv` in `data/`.
2. `python -m ml.train_model`

This trains Logistic Regression, Naive Bayes, Linear SVM, and Passive
Aggressive classifiers, prints an accuracy comparison, and saves
whichever performs best to `models/`. (Random Forest was in your
original comparison but is slow and rarely wins on high-dimensional
sparse TF-IDF text - swap it back in easily inside
`ml/train_model.py`'s `candidates` dict if you want it included.)

Note: the shipped model was trained on **scikit-learn 1.7.2** -
`requirements.txt` is pinned to that version to avoid the
`InconsistentVersionWarning` you'd get on a mismatched version. If you
retrain with a different scikit-learn version, that's fine too.

## Running tests

```bash
pytest
```

## Deployment

**Render / Railway**: connect your GitHub repo, set the
`FLASK_SECRET_KEY` env var, and both platforms will detect the
`Procfile` (`web: gunicorn app:app`) automatically.

**PythonAnywhere**: upload the project, create a virtualenv, install
`requirements.txt`, and point the WSGI file's `application` at
`app:app`.

In every case: set `FLASK_DEBUG=False` (the default) in production,
and never commit your real `.env` file.

## Security notes

- All SQL uses parameterized queries (`?` placeholders) - no string
  formatting into SQL.
- Jinja2 auto-escapes all template output, which prevents reflected
  XSS from submitted news text.
- The Flask secret key and all paths are read from environment
  variables - nothing is hardcoded.
- Input length is validated server-side (not just in JS, which a user
  could bypass).
- **Action needed on your end**: the MySQL password that was in
  `database.ipynb`/`test_connection.ipynb` was exposed in your
  upload. Since that code path is removed here, rotate that password
  if it's still active anywhere.
