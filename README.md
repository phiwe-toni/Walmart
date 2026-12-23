# Walmart Store Sales Analysis

A notebook analysis of weekly store sales, holidays, and related economic
features. The notebook includes summary statistics, quarterly comparisons,
and a simple linear-regression example for one store.

## Data

The notebook expects `Walmart_Store_Sales.csv` in the working directory. This
file is not included. The columns used by the notebook are `Store`, `Date`,
`Weekly_Sales`, `Holiday_Flag`, `Temperature`, `Fuel_Price`, `CPI`, and
`Unemployment`. The commonly used Walmart Recruiting store-sales data is
available from
[Kaggle](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data);
check that the downloaded file has the expected schema before running.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook
```

Open `Walmart project  (1).ipynb` and run the cells after placing the data file
in the working directory.

## Limitations

The notebook's in-sample fit is not a forecast-performance estimate. Use a
time-based holdout and compare with an appropriate baseline before making
claims about predictive accuracy.
