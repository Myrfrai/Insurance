# Medical Insurance Cost Predictor

This project predicts individual medical insurance charges from age, sex, BMI, number of children, smoking status, and region.

## Project workflow

- Exploratory data analysis is documented in `notebooks/regression_model.ipynb`.
- The notebook compares Linear Regression, Lasso, Random Forest, and Gradient Boosting.
- Models are evaluated with MAE, RMSE, test R2, and 5-fold cross-validated R2.
- Optuna is used to tune Lasso, Random Forest, and Gradient Boosting.
- MLflow tracks model parameters, metrics, and complete preprocessing pipelines.
- The Streamlit app uses the saved Random Forest pipeline from `pipeline.joblib`.

## Local setup

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in a browser.

## MLflow

Run the MLflow tracking cell in the notebook, then start the local UI from the project root:

```bash
mlflow ui --port 5000
```

Open `http://127.0.0.1:5000` to compare the model runs in the `medical-insurance-cost` experiment.

## Docker

Build the image from the project root:

```bash
docker build -f .Dockerfile -t medical-insurance-cost .
```

Run the application:

```bash
docker run --rm -p 8501:8501 medical-insurance-cost
```

Open `http://localhost:8501`.

## Files

- `app.py` - Streamlit prediction interface.
- `pipeline.joblib` - trained preprocessing and Random Forest pipeline.
- `data/insurance.csv` - source dataset.
- `notebooks/regression_model.ipynb` - analysis, training, evaluation, and MLflow tracking.
- `.Dockerfile` - Docker image definition.
