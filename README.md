# Stroke Risk Estimator
### Senior Capstone Project — Avi Shah

A machine learning web app that estimates stroke risk based on patient health data.
Built for educational purposes only — not intended for medical use.

---

## What This App Does

This app takes a patient's health information and uses a trained machine learning
model to estimate their probability of having a stroke. It displays:

- A visual risk gauge (low / moderate / high)
- The top factors raising and lowering their risk
- Personalized prevention tips based on their specific inputs
- F.A.S.T. stroke warning signs for public health awareness

---

## Model Summary

    Algorithm:          Logistic Regression (class_weight='balanced')
    Dataset:            Kaggle Healthcare Stroke Dataset (~5,110 patients)
    Train/Test Split:   80% training, 20% test (stratified)
    ROC-AUC:            0.8376 (5-fold cross-validation)
    PR-AUC:             0.2008 (5-fold cross-validation)
    Decision Threshold: 0.70 (tuned on validation set with guardrails)
    Recall @ threshold: 0.72 (catches 72% of actual stroke cases)

---

## How To Run The App

Follow these steps in order. Do not skip any steps.

---

### STEP 1 — Check that Python is installed

Open a terminal and type:

    python3 --version

You should see something like "Python 3.11.0". If you get an error,
download Python from: https://www.python.org/downloads/

---

### STEP 2 — Open a terminal inside this folder

On Mac:
    Right-click the stroke-risk-estimator folder
    Click "New Terminal at Folder"

On Windows:
    Open the stroke-risk-estimator folder in File Explorer
    Click the address bar at the top
    Type "cmd" and press Enter

---

### STEP 3 — Create a virtual environment

Type this exactly and press Enter:

    python3 -m venv venv

Wait for it to finish. This creates a self-contained Python environment
so the app's packages don't conflict with anything else on your computer.

---

### STEP 4 — Activate the virtual environment

On Mac/Linux, type:

    source venv/bin/activate

On Windows, type:

    venv\Scripts\activate

You will see (venv) appear at the start of your terminal line.
This confirms the virtual environment is active.

---

### STEP 5 — Install the required packages

Type this and press Enter:

    pip install -r requirements.txt

This installs all the Python libraries the app needs.
Wait for everything to finish — this may take 1-2 minutes.
You only need to do this once.

---

### STEP 6 — Launch the app

Type this and press Enter:

    streamlit run app.py

The app will open automatically in your browser.
If it does not open automatically, go to: http://localhost:8501

---

### STEP 7 — Use the app

1. Fill in the health information fields on the left
2. Click the blue "Calculate My Risk" button
3. View your estimated stroke probability and personalized tips

You can also click "Load High Risk Example" or "Load Low Risk Example"
to see how the model responds to different patient profiles.

---

### RETURNING USERS — How to reopen the app next time

You do not need to reinstall packages. Just do steps 4 and 6:

On Mac:
    source venv/bin/activate
    streamlit run app.py

On Windows:
    venv\Scripts\activate
    streamlit run app.py

---

## Project Structure

    stroke-risk-estimator/
    |
    |-- app.py                    Streamlit web application (main app)
    |-- requirements.txt          List of required Python packages
    |-- README.md                 This instruction file
    |-- stroke_analysis.ipynb     Full model training pipeline and results
    |
    |-- models/
    |   |-- stroke_model.pkl      Trained logistic regression model
    |   |-- model_meta.pkl        Threshold, feature names, and metadata
    |
    |-- data/
    |   |-- stroke_cleaned.csv    Cleaned dataset used for training
    |
    |-- visuals/
        |-- roc_curve.png         ROC curve chart
        |-- pr_curve.png          Precision-Recall curve chart
        |-- threshold_table.png   Threshold sweep table

---

## Important Disclaimer

This tool is strictly for educational purposes. It was trained on a small
and imbalanced dataset and does not account for many real clinical factors
including family history, medications, ethnicity, and others.

This tool must never be used to make real medical decisions.
Always consult a qualified healthcare provider for any health concerns.