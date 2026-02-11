from prophet import Prophet

def train_and_forecast(data, forecast_days, changepoint_scale):
    """
    Trains a Prophet model and generates future demand forecast.

    Parameters:
    data : DataFrame with columns ['ds', 'y']
    forecast_days : Number of days to forecast
    changepoint_scale : Controls trend flexibility

    Returns:
    model : Trained Prophet model
    forecast : DataFrame with predictions
    """

    # Initialize Prophet model
    model = Prophet(
        changepoint_prior_scale=changepoint_scale,
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )

    # Train model
    model.fit(data)

    # Create future dates
    future = model.make_future_dataframe(periods=forecast_days)

    # Generate forecast
    forecast = model.predict(future)

    return model, forecast
