ML Internship — Task Submissions

Tasks Completed


✅ Task 1: ML Classification Project
✅ Task 3: Model Deployment — API & Containerization
✅ Task 4: Responsible AI & Model Interpretation



Environment Setup

Python version: 3.10+

Install dependencies

bashpip install scikit-learn==1.5.0 pandas numpy matplotlib seaborn shap fastapi uvicorn

Or using requirements.txt:

bashpip install -r requirements.txt


Task 1 — ML Classification

Dataset: Titanic survival prediction (891 samples, 7 features)
Models: Logistic Regression vs Random Forest

Run the notebook

bashjupyter notebook task1_ml_classification.ipynb

Results Summary

ModelAccuracyF1ROC-AUCLogistic Regression0.67600.57350.6876Random Forest0.63130.53520.6561

Selected model: Logistic Regression (best ROC-AUC)


Task 3 — Model Deployment

Stack: FastAPI + Docker
Endpoints: GET /health, POST /predict, POST /predict_batch

Run locally with Python

bashpip install -r requirements.txt
python app.py
# Open: http://localhost:8000/docs

Run with Docker

bashdocker build -t titanic-api .
docker run -p 8000:8000 titanic-api
# Open: http://localhost:8000/docs

Sample curl request

bashcurl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"pclass":1,"sex":0,"age":29,"sibsp":0,"parch":0,"fare":84,"embarked":0}'

Sample response

json{
  "survived": 1,
  "survival_label": "Survived",
  "survival_probability": 0.82,
  "death_probability": 0.18
}


Task 4 — Responsible AI & Model Interpretation

Techniques: SHAP (TreeExplainer), subgroup accuracy analysis
Sensitive attributes analyzed: sex, pclass

Run the notebook

bashpip install shap
jupyter notebook task4_responsible_ai.ipynb

Key Findings


fare, sex, and pclass are the top 3 most important features (SHAP)
10% accuracy gap between female and male subgroups
3rd-class male passengers have lowest model accuracy (~55%)
Mitigation: fairness constraints via fairlearn, threshold tuning, class re-weighting



File Structure

ml-internship-tasks/
├── task1_ml_classification.ipynb   # Task 1 notebook
├── task4_responsible_ai.ipynb      # Task 4 notebook
├── app.py                          # Task 3 FastAPI app
├── Dockerfile                      # Task 3 container config
├── requirements.txt                # Python dependencies
├── task1_results.png               # Task 1 plots
├── task4_shap.png                  # Task 4 SHAP plots
└── README.md                       # This file
