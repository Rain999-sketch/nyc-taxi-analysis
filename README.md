# NYC Taxi Fare Analysis

An end-to-end data pipeline analyzing 19.5M NYC yellow taxi trip records using SQL, Python, and Excel.

## Project Overview

This project processes 19.5 million raw NYC TLC trip records (verified as **Jan to Jun 2023** despite the Kaggle CSV filename). It uses SQLite for schema cleaning and data-quality auditing, Python (Pandas, SciPy, Scikit-learn) for feature engineering, statistical testing, and linear regression, and Excel for an interactive stakeholder dashboard.

## Key Findings

* **The 5 AM Spike is an Airport Mix Effect:** Average fares spike to **$26.84** at 5 AM (~**$26.1** in the 200k sample). While non-airport trips at 5 AM average **$13.16**—driven by shorter early-morning trip distances (`2.46 mi` at 5 AM vs `3.19 mi` at 4 AM)—the share of airport-related trips jumps from **10.6%** at noon to **30.7%** at 5 AM.
* **Distance is the Primary Driver:** A linear regression model predicting `fare_amount` from distance, duration, passenger count, weekend, and airport flags achieved **R² = 0.954** and **MAE = $1.40** (improving MAE by 48% over the distance-only baseline of **R² = 0.928 / MAE = $2.67**).
* **The "Weekend" Myth:** Overall weekday vs. weekend fares show no statistically or practically meaningful difference (**p = 0.78, 95% CI [-$0.14, +$0.19]** in the 200k sample). However, this hides opposing extremes: **Saturday** is the cheapest day (**$18.06**) and **Sunday** is the most expensive (**$20.44**).
* **Vendor Data Discrepancies:** Caught a systematic reporting difference where Vendor 1 (CMT) bundles the `$2.50` congestion surcharge inside `extra` while also reporting it in `congestion_surcharge`, causing naive component sums to double-count `$2.50` on 97.5% of Vendor 1 trips. Also uncovered `528,530` empty-string (`''`) metadata rows in SQLite that excluded 100% of Vendor 6 (`5,096` trips).

## Dashboard Preview

[![Dashboard Preview](images/dashboard.png)](images/dashboard.png)

The Excel dashboard uses a 10,000-row sample (`9,949` valid after Excel outlier filtering) to keep Excel Online fast and responsive within spreadsheet limits, while the Python model filters extreme/implausible trips from a 200,000-row sample (`198,945` valid).

## Tech Stack & Pipeline

1. **SQL (SQLite):** Loaded 2.23 GB CSV, audited true monthly date coverage, caught `528,530` empty-string (`''`) blanks, verified duplicates via CTE, removed `1.32M` invalid rows, and exported `18.2M` cleaned records.
2. **Python (Pandas, SciPy, Scikit-learn):** Merged split `Airport_fee` columns, resolved Vendor 1 surcharge double-counting, engineered trip metrics, filtered implausible trips using domain-informed bounds, ran Welch's t-test, and trained linear regression diagnostics.
3. **Excel (Online):** Built PivotTables, helper filter flags, slicers, and KPI cards for an interactive stakeholder dashboard.

## Repository Structure

* `report/` - The complete PDF report
* `sql/` - The SQL cleaning and audit script
* `python/` - The Python analysis and modeling script
* `excel/` - The interactive Excel dashboard
* `data/` - A 10,000-row sample of the cleaned data
* `images/` - Dashboard preview image

## How to Reproduce

1. Download the raw dataset from [Kaggle](https://www.kaggle.com/datasets/nagasai524/nyc-taxi-trip-records-from-jan-2023-to-jun-2023).
2. Run `sql/clean_taxi_trips.sql` in SQLite to generate `taxi_trips_final.csv`.
3. Run `python/analysis.py` to generate EDA outputs, plots, and `taxi_analysis_report.xlsx`.
4. Open the workbook in `excel/` to explore the interactive dashboard.
