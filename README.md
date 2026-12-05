# Used Cars Price Analysis - EDA and Machine Learning

End-to-end analysis of a used car listings dataset: data cleaning, exploratory analysis, outlier treatment and two machine learning models with scikit-learn, plus an executive summary with business recommendations.

## Workflow

1. **Data cleaning:** duplicates, missing values, and type conversion of mileage (`"51,000 mi."`) and price (`"$10,300"`)
2. **EDA:** correlation matrix, pairplot, price by brand, price vs mileage by transmission
3. **Outliers:** IQR detection and capping at the 1st-99th percentiles
4. **Regression:** Linear Regression to predict price
5. **Classification:** Logistic Regression to flag "expensive" cars (top 30% by price)
6. **Executive summary:** findings and proposals (dynamic pricing, data quality, monitoring dashboard)

## Results

| Model | Metric | Value |
|---|---|---|
| Linear Regression | R² | 0.353 |
| Linear Regression | RMSE | $35,240 |
| Logistic Regression | ROC AUC | 0.901 |
| Logistic Regression | Accuracy | 0.84 |

Features: model year, mileage, brand (top 10 + Other), transmission and fuel type. Preprocessing is done with `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) inside a scikit-learn `Pipeline`.

## Tech stack

Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter

## Project structure

```
analisis_autos.ipynb   Full analysis (with outputs)
data/used_cars.csv     Raw dataset (4,009 listings)
requirements.txt
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
jupyter notebook analisis_autos.ipynb
```

Running the notebook also writes `data/used_cars_cleaned.csv`.

## Dataset

Used car listings dataset (4,009 rows, 12 columns) from Kaggle: [Used Car Price Prediction Dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset).

## Author

Gabriel Ortiz García - Software Engineering, Universidad Politécnica de Santa Rosa Jáuregui (UPSRJ)

## License

Code under MIT. The dataset belongs to its original authors.
