# CardioLens

An interactive, local machine-learning project built around the public
Cardiovascular Disease dataset on Kaggle. It validates and explores the source
data, evaluates a trained Extra Trees classifier on held-out records, and
predicts labels for uploaded CSV datasets.

> **Educational use only.** Dataset labels and model outputs are not medical
> advice, a diagnosis, or an individual clinical risk assessment. Do not use
> this project to make healthcare decisions.

## Project Screenshots

### Dashboard
![CardioLens Dashboard](dashboard.png)

### Dataset
![CardioLens Dataset](dataset.png)

### Upload Data
![Data](Upload_data.png)

### Predictions
![Predictions](Predictions.png)



## Run on Windows

From this project folder, run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser. The CSV is included at
`data/cardio_train.csv`, so neither Kaggle credentials nor a separate download
are required to run it.

## Run tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

## What is included

- **Overview:** dataset size, source-label distribution, and age-group summary.
- **Explore data:** age and label filters, feature relationships, and a record
  preview.
- **Model & predictions:** a stratified 80/20 holdout evaluation with accuracy,
  precision, recall, ROC AUC, confusion matrix, feature importance, and
  batch predictions for uploaded records.
- **Data quality:** drops missing or duplicate records and implausible
  measurements before analysis. The app shows only the retained records.

The model uses age in years, gender code, BMI, blood pressure, cholesterol,
glucose, smoking, alcohol intake, and physical activity. Training is
deterministic with a fixed random seed. Evaluation metrics come from a held-out
test split; the model used for uploaded predictions is then fit on the full
validated labeled dataset. Model feature importance is descriptive and does
not imply causation.

### Predict from your own records

Open **Model & predictions**, download the CSV template, fill in one row per
record, then upload it. The original Kaggle schema is accepted (`age` in days,
`height` in cm, `weight` in kg, plus the other source feature columns); `id` is
optional and `cardio` is ignored. Alternatively, provide `age_years` and `bmi`
instead of the source age/height/weight columns. The app validates every row,
shows predicted class labels and their model scores, and lets you download the
results as a CSV. No records are saved by the app.
Rows with missing or out-of-range values are excluded and their count is shown
before results; if no valid rows remain, the app explains that the file cannot
be used.

## Data source and limitations

Dataset: [Cardiovascular Disease dataset on Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset)
by sulianova. The source describes 70,000 examination records and a binary
`cardio` label. The original source file is distributed in this project as
`data/cardio_train.csv`; please review Kaggle's current dataset terms before
redistribution.

The linked Kaggle notebook
[Exp2_Section_A_B_C](https://www.kaggle.com/code/dikshanta/exp2-section-a-b-c)
identifies a private data source and its notebook content is not available
through the public download endpoint. This project therefore implements a
standalone workflow using the public dataset above; it does not reproduce or
depend on that notebook.
