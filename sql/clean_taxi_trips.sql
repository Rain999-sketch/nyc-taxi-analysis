--------------------------------------------------------------------
-- NYC Taxi Data Cleaning Script (SQLite)
-- Author: Rain999-sketch
-- Purpose: Clean 19.5M rows (Jan–Jun 2023) of NYC TLC trip records
-- Dataset: nyc_yellow_taxi_trip_records_from_Jan_to_Aug_2023.csv
-- Output: taxi_trips_final.csv (18,169,048 rows)
--------------------------------------------------------------------


-- ==========================================
-- STEP 1: IMPORT RAW CSV (SQLite CLI dot-commands)
-- ==========================================
.mode csv
.import nyc_yellow_taxi_trip_records_from_Jan_to_Aug_2023.csv taxi_trips


-- ==========================================
-- STEP 2: INITIAL INSPECTION & DATE-RANGE AUDIT
-- ==========================================
-- Check total row count
SELECT COUNT(*) FROM taxi_trips;
-- Result: 19,493,059 rows


-- Preview the first 5 rows
SELECT * FROM taxi_trips LIMIT 5;
-- Result: row 1 became column headers during .import; "?" is the CSV's unnamed row-index column


-- Verify true monthly date coverage (Jan-Jun vs Jan-Aug)
SELECT
    substr(tpep_pickup_datetime, 1, 7) AS pickup_month,
    COUNT(*) AS trip_count
FROM taxi_trips
GROUP BY substr(tpep_pickup_datetime, 1, 7)
ORDER BY pickup_month;
-- Result: 2023-01 (3,066,684) through 2023-06 (3,307,139);
-- sums to all 19,493,059 rows (dataset covers Jan-Jun 2023 only)


-- ==========================================
-- STEP 3: DATA TYPE AUDIT
-- ==========================================
-- Check declared schema (types may be blank due to SQLite dynamic typing)
PRAGMA table_info(taxi_trips);


-- Check actual storage class of values
SELECT typeof(VendorID), typeof(fare_amount) FROM taxi_trips LIMIT 1;
-- Result: both 'text'; confirms raw data is stored as text


-- ==========================================
-- STEP 4: NULL & EMPTY-STRING CHECK
-- ==========================================
-- Initial non-null check (SQLite .import stores blanks as '' rather than SQL NULL)
SELECT COUNT(*), COUNT(VendorID), COUNT(fare_amount) FROM taxi_trips;
-- Result: all counts equal 19,493,059 (COUNT() misses empty strings)


-- Explicit empty-string check across key columns
SELECT
    COUNT(*) AS total,
    SUM(CASE WHEN VendorID IS NULL OR TRIM(VendorID) = '' THEN 1 ELSE 0 END) AS blank_vendor,
    SUM(CASE WHEN passenger_count IS NULL OR TRIM(passenger_count) = '' THEN 1 ELSE 0 END) AS blank_pax,
    SUM(CASE WHEN RatecodeID IS NULL OR TRIM(RatecodeID) = '' THEN 1 ELSE 0 END) AS blank_rate,
    SUM(CASE WHEN store_and_fwd_flag IS NULL OR TRIM(store_and_fwd_flag) = '' THEN 1 ELSE 0 END) AS blank_flag,
    SUM(CASE WHEN fare_amount IS NULL OR TRIM(fare_amount) = '' THEN 1 ELSE 0 END) AS blank_fare
FROM taxi_trips;
-- Result: blank_vendor=0, blank_fare=0, but 528,530 rows (2.71%) have blank
-- passenger_count, RatecodeID, and store_and_fwd_flag simultaneously


-- ==========================================
-- STEP 5: DUPLICATE CHECK
-- ==========================================
-- Preview first 10 duplicate natural keys (pickup, dropoff, fare, distance)
SELECT tpep_pickup_datetime, tpep_dropoff_datetime, fare_amount,
       trip_distance, COUNT(*)
FROM taxi_trips
GROUP BY tpep_pickup_datetime, tpep_dropoff_datetime, fare_amount,
         trip_distance
HAVING COUNT(*) > 1
LIMIT 10;


-- Verify exact duplicate group and row counts using a CTE
WITH dup_groups AS (
    SELECT
        tpep_pickup_datetime,
        tpep_dropoff_datetime,
        fare_amount,
        trip_distance,
        COUNT(*) AS cnt
    FROM taxi_trips
    GROUP BY
        tpep_pickup_datetime,
        tpep_dropoff_datetime,
        fare_amount,
        trip_distance
    HAVING COUNT(*) > 1
)
SELECT
    COUNT(*) AS dup_groups,
    SUM(cnt) AS total_dup_rows
FROM dup_groups;
-- Result: 1,016 duplicate groups totaling exactly 2,032 rows (every group had count 2)
-- Note: I chose NOT to dedupe on this partial natural key because rows with identical
-- keys but different VendorID or payment_type could be legitimately distinct trips.
-- I used SELECT DISTINCT instead, which removes only rows identical across all 20 columns.


-- ==========================================
-- STEP 6: LOGICAL CONSISTENCY CHECK
-- ==========================================
-- Find trips where dropoff is before or equal to pickup
SELECT COUNT(*) FROM taxi_trips WHERE tpep_dropoff_datetime <= tpep_pickup_datetime;
-- Result: 7,434 impossible trips


-- ==========================================
-- STEP 7: OUTLIER SCAN
-- ==========================================
-- First pass: MIN/MAX directly on text columns returned incorrect results
-- because SQLite compares strings lexicographically ('999.0' > '386983.63').
-- Corrected query casts to REAL / INTEGER before aggregation.
SELECT
    MAX(CAST(fare_amount AS REAL)) AS max_fare,
    MIN(CAST(fare_amount AS REAL)) AS min_fare,
    MAX(CAST(trip_distance AS REAL)) AS max_distance,
    MIN(CAST(trip_distance AS REAL)) AS min_distance,
    MAX(CAST(passenger_count AS INTEGER)) AS max_passengers,
    MIN(CAST(passenger_count AS INTEGER)) AS min_passengers
FROM taxi_trips;
-- Result: min fare = -959.9, max fare = 386,983.63,
-- max distance = 342,344.85 miles, max passengers = 9


-- ==========================================
-- STEP 8: CATEGORICAL VALUE AUDIT
-- ==========================================
-- Check distinct values in categorical columns
SELECT DISTINCT RatecodeID FROM taxi_trips;
-- Result: includes invalid 99.0 and empty ''


SELECT DISTINCT store_and_fwd_flag FROM taxi_trips;
-- Result: includes empty ''


SELECT DISTINCT payment_type FROM taxi_trips;
-- Result: valid (1, 2, 3, 4)


-- ==========================================
-- STEP 9: BUILD THE FINAL CLEAN TABLE
-- ==========================================
-- Broad structural filters applied in SQL (stricter physical/rate-card bounds
-- applied downstream in Python and Excel):
--   fare_amount > 0 (remove refunds and zero/negative errors)
--   trip_distance > 0 AND < 1000 (remove zero-distance and extreme errors)
--   passenger_count between 1 and 6 (also removes blanks since CAST('' AS INT) = 0)
--   dropoff > pickup (remove non-positive duration trips)
--   RatecodeID in valid range (1-6)
--   store_and_fwd_flag standardized to Y/N
--   Exact row duplicates removed with SELECT DISTINCT


CREATE TABLE taxi_trips_final AS
SELECT DISTINCT
    CAST(VendorID AS INTEGER) AS VendorID,
    tpep_pickup_datetime,
    tpep_dropoff_datetime,
    CAST(passenger_count AS INTEGER) AS passenger_count,
    CAST(trip_distance AS REAL) AS trip_distance,
    CAST(RatecodeID AS INTEGER) AS RatecodeID,
    UPPER(TRIM(store_and_fwd_flag)) AS store_and_fwd_flag,
    CAST(PULocationID AS INTEGER) AS PULocationID,
    CAST(DOLocationID AS INTEGER) AS DOLocationID,
    CAST(payment_type AS INTEGER) AS payment_type,
    CAST(fare_amount AS REAL) AS fare_amount,
    CAST(extra AS REAL) AS extra,
    CAST(mta_tax AS REAL) AS mta_tax,
    CAST(tip_amount AS REAL) AS tip_amount,
    CAST(tolls_amount AS REAL) AS tolls_amount,
    CAST(improvement_surcharge AS REAL) AS improvement_surcharge,
    CAST(total_amount AS REAL) AS total_amount,
    CAST(congestion_surcharge AS REAL) AS congestion_surcharge,
    CAST(Airport_fee_20 AS REAL) AS Airport_fee_20,
    CAST(airport_fee_21 AS REAL) AS airport_fee_21
FROM taxi_trips
WHERE CAST(fare_amount AS REAL) > 0
  AND CAST(trip_distance AS REAL) > 0
  AND CAST(trip_distance AS REAL) < 1000
  AND CAST(passenger_count AS INTEGER) > 0
  AND CAST(passenger_count AS INTEGER) <= 6
  AND tpep_dropoff_datetime > tpep_pickup_datetime
  AND CAST(RatecodeID AS INTEGER) IN (1, 2, 3, 4, 5, 6)
  AND UPPER(TRIM(store_and_fwd_flag)) IN ('Y', 'N');


-- ==========================================
-- STEP 10: VERIFY CLEANED TABLE & FILTER AUDIT
-- ==========================================
-- Check final row count
SELECT COUNT(*) FROM taxi_trips_final;
-- Result: 18,169,048 rows (1,324,011 rows removed, 6.8% of original)


-- Audit per-filter failure counts (non-exclusive; rows can fail multiple filters)
SELECT
    COUNT(*) AS total_raw,
    SUM(CASE WHEN CAST(fare_amount AS REAL) <= 0 THEN 1 ELSE 0 END) AS bad_fare,
    SUM(CASE WHEN CAST(trip_distance AS REAL) <= 0 OR CAST(trip_distance AS REAL) >= 1000 THEN 1 ELSE 0 END) AS bad_dist,
    SUM(CASE WHEN CAST(passenger_count AS INTEGER) <= 0 OR CAST(passenger_count AS INTEGER) > 6 THEN 1 ELSE 0 END) AS bad_pax,
    SUM(CASE WHEN tpep_dropoff_datetime <= tpep_pickup_datetime THEN 1 ELSE 0 END) AS bad_time,
    SUM(CASE WHEN CAST(RatecodeID AS INTEGER) NOT IN (1, 2, 3, 4, 5, 6) THEN 1 ELSE 0 END) AS bad_rate,
    SUM(CASE WHEN UPPER(TRIM(store_and_fwd_flag)) NOT IN ('Y', 'N') THEN 1 ELSE 0 END) AS bad_flag
FROM taxi_trips;
-- Result: bad_fare=179,774 | bad_dist=270,597 | bad_pax=856,387 | bad_time=7,434 | bad_rate=623,685 | bad_flag=528,530


-- Check if dropped rows skew by VendorID
SELECT
    VendorID,
    COUNT(*) AS total_rows,
    SUM(CASE WHEN TRIM(RatecodeID) = '' OR CAST(RatecodeID AS INTEGER) NOT IN (1, 2, 3, 4, 5, 6) THEN 1 ELSE 0 END) AS bad_rate,
    SUM(CASE WHEN TRIM(passenger_count) = '' OR CAST(passenger_count AS INTEGER) <= 0 OR CAST(passenger_count AS INTEGER) > 6 THEN 1 ELSE 0 END) AS bad_pax
FROM taxi_trips
GROUP BY VendorID;
-- Result: Vendor 6 (5,096 rows) was 100% excluded; Vendor 1 had 8.84% bad_pax vs Vendor 2's 2.72%


-- Preview the cleaned table
SELECT * FROM taxi_trips_final LIMIT 5;


-- Confirm schema and data types
PRAGMA table_info(taxi_trips_final);
SELECT typeof(VendorID), typeof(fare_amount) FROM taxi_trips_final LIMIT 1;
-- Result: 'integer' and 'real'; CAST() worked


-- ==========================================
-- STEP 11: SAVE DATABASE AND EXPORT TO CSV
-- ==========================================
-- Save the database for future queries
.save taxi_trips.db


-- Export the cleaned table to CSV for Python and Excel
.mode csv
.headers on
.output taxi_trips_final.csv
SELECT * FROM taxi_trips_final;
.output stdout 