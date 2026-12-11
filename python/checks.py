import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

cols = [
    'tpep_pickup_datetime', 'tpep_dropoff_datetime', 'passenger_count',
    'trip_distance', 'RatecodeID', 'PULocationID', 'DOLocationID',
    'fare_amount', 'Airport_fee_20', 'airport_fee_21'
]
dtype_dict = {
    'passenger_count': 'int8',
    'trip_distance': 'float32',
    'RatecodeID': 'int8',
    'PULocationID': 'int16',
    'DOLocationID': 'int16',
    'fare_amount': 'float32',
    'Airport_fee_20': 'float32',
    'airport_fee_21': 'float32'
}

print("Loading data...")
sw = pd.read_csv(
    'taxi_trips_final.csv',
    usecols=cols,
    dtype=dtype_dict,
    parse_dates=['tpep_pickup_datetime', 'tpep_dropoff_datetime']
)

sw['airport_fee'] = (sw['Airport_fee_20'] + sw['airport_fee_21']).astype('float32')
sw['trip_duration_min'] = ((sw['tpep_dropoff_datetime'] - sw['tpep_pickup_datetime']).dt.total_seconds() / 60).astype('float32')
sw['avg_speed_mph'] = (sw['trip_distance'] / (sw['trip_duration_min'] / 60)).astype('float32')
sw['pickup_hour'] = sw['tpep_pickup_datetime'].dt.hour.astype('int8')
sw['pickup_day_of_week'] = sw['tpep_pickup_datetime'].dt.dayofweek.astype('int8')
sw['pickup_month'] = sw['tpep_pickup_datetime'].dt.month.astype('int8')

airport_zones = [1, 132, 138]
sw['is_airport_trip'] = (
    sw['PULocationID'].isin(airport_zones) |
    sw['DOLocationID'].isin(airport_zones) |
    sw['RatecodeID'].isin([2, 3])
).astype('int8')

sw_valid = sw[
    (sw['fare_amount'] >= 3.0) & (sw['fare_amount'] < 150.0) &
    (sw['trip_distance'] >= 0.05) & (sw['trip_distance'] < 100.0) &
    (sw['trip_duration_min'] >= 1.0) & (sw['trip_duration_min'] < 180.0) &
    (sw['avg_speed_mph'] < 80.0)
].copy()
del sw
sw_valid['is_weekend'] = (sw_valid['pickup_day_of_week'] >= 5).astype('int8')

# 1) Day-of-week breakdown (0=Mon .. 6=Sun)
print("\n---- CHECK 1: DAY OF WEEK (ALL VALID DATA) ----")
dow_summary = sw_valid.groupby('pickup_day_of_week').agg(
    trips=('fare_amount', 'count'),
    avg_fare=('fare_amount', 'mean'),
    avg_dist=('trip_distance', 'mean'),
    airport_share=('is_airport_trip', 'mean')
).reset_index()
dow_summary['airport_pct'] = (dow_summary['airport_share'] * 100).round(2)
print(dow_summary[['pickup_day_of_week', 'trips', 'avg_fare', 'avg_dist', 'airport_pct']].round(2))

# 2) Airport fee by month ($1.25 vs $1.75)
print("\n---- CHECK 2: AIRPORT FEE BY MONTH ----")
af_trips = sw_valid[sw_valid['airport_fee'] > 0]
print(af_trips.groupby('pickup_month')['airport_fee'].value_counts())

# 3) Exact % of 5 AM airport trips heading INTO airports
print("\n---- CHECK 3: 5 AM AIRPORT TRIPS HEADING IN ----")
five_am_air = sw_valid[(sw_valid['pickup_hour'] == 5) & (sw_valid['is_airport_trip'] == 1)]
heading_in_pct = (~five_am_air['PULocationID'].isin(airport_zones)).mean() * 100
print(f"5 AM airport-related trips: {len(five_am_air):,}")
print(f"Share starting OUTSIDE airports (heading in): {heading_in_pct:.2f}%")

# 4) RatecodeID == 1 only regression (on 200k sample)
print("\n---- CHECK 4: RATECODE 1 ONLY REGRESSION ----")
sw_eda = sw_valid.sample(200000, random_state=42)
sub = sw_eda[sw_eda['RatecodeID'] == 1]
features = ['trip_distance', 'trip_duration_min', 'passenger_count', 'is_weekend', 'is_airport_trip']

X_train, X_test, y_train, y_test = train_test_split(
    sub[features], sub['fare_amount'], test_size=0.2, random_state=42
)
m = LinearRegression()
m.fit(X_train, y_train)
pred = m.predict(X_test)

print(f"Ratecode 1 test rows: {len(y_test):,}")
print(f"R-squared: {r2_score(y_test, pred):.4f}")
print(f"MAE: ${mean_absolute_error(y_test, pred):.2f}")
for f, c in zip(features, m.coef_):
    print(f"  {f}: {c:.4f}")
print(f"  Intercept: {m.intercept_:.2f}")

# Check if dropping missing/invalid passengers biased our core metrics
kept = sw[sw['passenger_count'] > 0]
dropped = sw[sw['passenger_count'] <= 0]
print("\n---- BIAS CHECK: KEPT VS DROPPED PASSENGERS ----")
print("Kept Means:\n", kept[['fare_amount', 'trip_distance']].mean())
print("\nDropped Means:\n", dropped[['fare_amount', 'trip_distance']].mean())

# 5) Passenger Count Bias Check
kept = sw[sw['passenger_count'] > 0]
dropped = sw[sw['passenger_count'] <= 0]
print("\n---- BIAS CHECK: KEPT VS DROPPED PASSENGERS ----")
print("Kept Means (Fare/Dist):\n", kept[['fare_amount', 'trip_distance']].mean().round(2))
print("Dropped Means (Fare/Dist):\n", dropped[['fare_amount', 'trip_distance']].mean().round(2))

# 6) Revenue per minute hypothesis (U-shape check)
# Calculate fare per occupied minute
sw['fare_per_min'] = sw['fare_amount'] / sw['trip_duration_min']
# Group by distance bin (re-using your logic from analysis.py)
rev_by_dist = sw.groupby('distance_bin')['fare_per_min'].median().round(2)
print("\n---- REVENUE PER MINUTE BY DISTANCE BIN ----")
print(rev_by_dist)