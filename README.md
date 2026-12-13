# NYC Taxi Fare Analysis

An end-to-end data pipeline analyzing 19.5M NYC yellow taxi trip records using SQL, Python, Excel, and Power BI.

## Project Overview

This project processes 19.5 million raw NYC TLC trip records (verified as **Jan to Jun 2023** despite the Kaggle CSV filename). It uses SQLite for schema cleaning and data-quality auditing, Python (Pandas, SciPy, Scikit-learn) for feature engineering, statistical testing, and linear regression, Excel for an interactive stakeholder dashboard, and Power BI for Star Schema and DAX modeling.

## Key Findings

* **The 5 AM Spike is an Airport Mix Effect:** Average fares spike to **$26.84** at 5 AM (~**$26.1** in the 200k sample). Airport-related share jumps from **10.6%** at noon to **30.7%** at 5 AM (with **60.78%** originating outside airports heading in), while non-airport 5 AM trips drop to **$13.16** due to shorter early-morning trip distances (`2.46 mi` at 5 AM vs. `3.19 mi` at 4 AM).
* **Distance Drives Variance; Airport Tariffs Drive Residual Error:** Linear regression predicting `fare_amount` achieved **R² = 0.954** and **MAE = $1.40**—cutting prediction error by **48%** vs. the distance-only baseline (**R² = 0.928, MAE = $2.67**). Fitting the model on standard metered trips (`RatecodeID = 1`) alone reaches **R² = 0.990** and **MAE = $0.70**, suggesting remaining error is concentrated in JFK flat-rate (`$70`) and Newark (`+$20`) tariffs.
* **The "Weekend" & Sunday Airport Mix:** Overall weekday vs. weekend fares show no meaningful difference (**p = 0.78, 95% CI [-$0.14, +$0.19]** in the 200k sample). Splitting by day reveals **Saturday** is the cheapest day (**$18.06** in 200k; **$18.08** full data) and **Sunday** is the priciest (**$20.44** in 200k; **$20.24** full data)—largely explained by Sunday's **1.7×** higher airport share (**14.04% vs. 8.13%** on Saturday across 18M valid trips).
* **Vendor & Fee Data Discrepancies:** Traced a `24.85%` sum mismatch to Vendor 1 (CMT) bundling the `$2.50` congestion surcharge inside `extra` while also reporting it in `congestion_surcharge` (`97.5%` of Vendor 1 trips vs. `0.05%` of Vendor 2). Also caught `528,530` empty-string (`''`) metadata rows in SQLite (excluding 100% of Vendor 6's `5,096` trips), merged split `Airport_fee` columns, and verified the `$1.25 → $1.75` airport access fee increase in April 2023.

## Dashboard Preview

[![Dashboard Preview](images/dashboard.png)](images/dashboard.png)

The Excel dashboard uses a 10,000-row sample (`9,949` valid after Excel outlier filtering) to keep Excel Online fast and responsive within spreadsheet limits, while Python runs core modeling on a filtered 200,000-row sample (`198,945` valid) and verifies key mix-effect metrics across all 18M valid rows (`python/checks.py`).

## Tech Stack & Pipeline

1. **SQL (SQLite):** Loaded 2.23 GB CSV, audited monthly date coverage (`Jan–Jun 2023`), caught `528,530` empty-string (`''`) blanks, verified duplicates via CTE, removed `1.32M` invalid rows, and exported `18.2M` cleaned records.
2. **Python (Pandas, SciPy, Scikit-learn):** Merged split `Airport_fee` columns, corrected Vendor 1 surcharge double-counting, filtered implausible trips, ran Welch's t-test, trained regression diagnostics, and validated Sunday/Ratecode-1 sensitivity checks.
3. **Excel (Online):** Built PivotTables, helper filter flags (`is_valid_trip`), slicers, and KPI cards for an interactive stakeholder dashboard.
4. **Power BI (Desktop):** Built a companion Star Schema (`Dim_Payment` linked `1:*` to the trips sample) with dynamic DAX measures (`DIVIDE`, `CALCULATE`).

## Repository Structure

* `report/` - The complete PDF report (`NYC_Taxi_Fare_Analysis.pdf`)
* `sql/` - SQL cleaning and data-quality audit script (`clean_taxi_trips.sql`)
* `python/` - Main analysis (`analysis.py`) and follow-up verification checks (`checks.py`)
* `excel/` - Interactive Excel dashboard (`NYC_Taxi_Dashboard.xlsx`) and Python summary export
* `powerbi/` - Companion Power BI Desktop file (`NYC_Taxi_Dashboard.pbix`)
* `data/` - 10,000-row cleaned sample CSV
* `images/` - Dashboard preview image

## How to Reproduce

1. Download the raw dataset from [Kaggle](https://www.kaggle.com/datasets/nagasai524/nyc-taxi-trip-records-from-jan-2023-to-jun-2023).
2. Run `sql/clean_taxi_trips.sql` in SQLite to generate `taxi_trips_final.csv`.
3. Run `python/analysis.py` for EDA, regression, plots, and `taxi_analysis_report.xlsx` (and `python/checks.py` for full-data follow-up checks).
4. Open `excel/NYC_Taxi_Dashboard.xlsx` or `powerbi/NYC_Taxi_Dashboard.pbix` to explore the interactive dashboards.