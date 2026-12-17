
import pandas as pd
import numpy as np


def create_features(data):

    # 1. Determine the next forecast timestamp
    last_timestamp = data.index[-1]

    forecast_timestamp = (
        last_timestamp + pd.Timedelta(hours=1)
    )

    # 2. Extract calendar features
    hour = forecast_timestamp.hour
    day_of_week = forecast_timestamp.dayofweek
    month = forecast_timestamp.month

    is_weekend = int(day_of_week >= 5)

    # 3. Extract lag features
    lag_1 = data['Appliances'].iloc[-1]
    lag_2 = data['Appliances'].iloc[-2]
    lag_24 = data['Appliances'].iloc[-24]

    # 4. Calculate cyclical features
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    day_sin = np.sin(2 * np.pi * day_of_week / 7)
    day_cos = np.cos(2 * np.pi * day_of_week / 7)

    # 5. Construct model input
    features = {
        'hour_of_day': hour,
        'day_of_week': day_of_week,
        'month': month,
        'is_weekend': is_weekend,
        'lag_1': lag_1,
        'lag_2': lag_2,
        'lag_24': lag_24,
        'hour_sin': hour_sin,
        'hour_cos': hour_cos,
        'day_sin': day_sin,
        'day_cos': day_cos
    }

    # 6. Convert to a DataFrame
    feature_df = pd.DataFrame(
        [features],
        index=[forecast_timestamp]
    )

    feature_df.index.name = 'date'

    return feature_df
