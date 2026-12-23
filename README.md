# 🎫 TicketSort – AI Customer Support Triage

TicketSort is an end-to-end NLP & Machine Learning support triage web app and REST API. Customers submit issues through a support portal, and a FastAPI + Scikit-learn backend automatically classifies each ticket into the right department (`Billing`, `Technical`, `Delivery`, `General`), assigns priority (`High`, `Medium`, `Low`), flags low-confidence predictions for human review, and populates a prioritized Support Agent Inbox.

## ✨ Features

- **Customer Support Portal:** Custom HTML/CSS/JS intake form simulating real customer submissions with behind-the-scenes AI routing details.
- **Support Agent Inbox:** Prioritized triage queue (`High` → `Medium` → `Low`) with live department & priority filtering.
- **REST API + Interactive Docs:** Powered by **FastAPI** (`GET /api/tickets`, `POST /api/tickets`, `GET /api/metrics`) with automatic Swagger UI at `/docs`.
- **Hybrid ML + Rules Engine:** Combines `TF-IDF` + `LogisticRegression` classification with urgency keyword rules and a configurable confidence threshold.
- **Prediction Explainability:** Extracts the top `TF-IDF` weighted words/phrases driving each classification.
- **Model Benchmarking:** Compares `LogisticRegression`, `MultinomialNB`, and `RandomForest` with 5-Fold Cross-Validation, Macro F1-score, and a Confusion Matrix.

## 📊 Model Evaluation Summary

Evaluated on a stratified 80/20 split (`data/tickets.csv`, 120 labeled tickets):

| Model | 5-Fold CV F1 | Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: |
| **LogisticRegression** *(Winner)* | **0.669** | **0.708** | **0.713** |
| MultinomialNB | 0.604 | 0.625 | 0.615 |
| RandomForest | 0.417 | 0.625 | 0.638 |

## 🛠 Tech Stack

- **Backend & ML:** Python, FastAPI, Uvicorn, Scikit-learn, Pandas, Joblib
- **Frontend:** HTML5, CSS3, Vanilla JavaScript (`fetch` API)
- **Testing:** Pytest

## 📁 Project Structure

```text
ticketsort/
├── data/
│   └── tickets.csv                # Labeled training dataset
├── models/
│   ├── ticket_classifier.joblib   # Trained TF-IDF + LogisticRegression pipeline
│   └── metrics.json               # Model comparison & confusion matrix metrics
├── static/
│   └── index.html                 # Customer Portal & Support Agent Inbox UI
├── tests/
│   └── test_classifier.py         # Unit tests for priority, classification & batch triage
├── api.py                         # FastAPI server & REST endpoints
├── classifier.py                  # Inference, priority rules & TF-IDF explainability
├── train.py                       # Training, 5-fold CV comparison & evaluation script
├── requirements.txt
└── README.md