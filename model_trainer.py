import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import pickle
from scipy import stats

# Configuration
DATA_FILE = "data/nifty50_historical.json"
MODEL_FILE = "models/nifty50_model.pkl"
PREDICTION_FILE = "data/nifty50_future.json"
TICKER = "^NSEI"

def ensure_directories():
    """Create required directories if they don't exist"""
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

def load_data():
    """Load and validate historical data"""
    if not os.path.exists(DATA_FILE):
        print(f"Error: Data file not found at {DATA_FILE}")
        print("Please run data_generator.py first")
        return None
    
    try:
        with open(DATA_FILE, 'r') as f:
            data = json.load(f)
        
        if not data:
            print("Error: Data file is empty")
            return None
            
        df = pd.DataFrame(data)
        df['date'] = pd.to_datetime(df['date'])
        df['close'] = pd.to_numeric(df['close'])
        return df.dropna()
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def calculate_trend_indicators(prices, windows=[5, 10, 20]):
    """Calculate multiple trend indicators"""
    trends = {}
    for window in windows:
        if len(prices) >= window:
            x = np.arange(window)
            slope, _, _, _, _ = stats.linregress(x, prices[-window:])
            trends[f'trend_{window}'] = slope
        else:
            trends[f'trend_{window}'] = 0.0
    return trends

def preprocess_data(data):
    """Feature engineering pipeline"""
    # Basic features
    data = data.copy()
    data['day'] = data['date'].dt.day
    data['month'] = data['date'].dt.month
    data['year'] = data['date'].dt.year
    data['day_of_week'] = data['date'].dt.dayofweek
    data['day_of_year'] = data['date'].dt.dayofyear
    
    # Price movements
    data['daily_return'] = data['close'].pct_change()
    
    # Lag features
    lags = [1, 2, 3, 5, 7, 10, 14, 20, 30]
    for lag in lags:
        data[f'lag_{lag}'] = data['close'].shift(lag)
        data[f'return_{lag}'] = data['daily_return'].shift(lag)
    
    # Rolling statistics
    windows = [3, 5, 7, 10, 14, 20, 30]
    for window in windows:
        data[f'rolling_mean_{window}'] = data['close'].rolling(window).mean()
        data[f'rolling_std_{window}'] = data['close'].rolling(window).std()
        data[f'rolling_min_{window}'] = data['close'].rolling(window).min()
        data[f'rolling_max_{window}'] = data['close'].rolling(window).max()
    
    # Volatility
    data['volatility_7'] = data['daily_return'].rolling(7).std()
    data['volatility_30'] = data['daily_return'].rolling(30).std()
    
    # Drop NA values created by features
    return data.dropna()

def train_model():
    """Train and save prediction model"""
    ensure_directories()
    
    data = load_data()
    if data is None:
        return None
    
    processed_data = preprocess_data(data)
    if len(processed_data) == 0:
        print("Error: No valid data after preprocessing")
        return None
    
    # Prepare features
    exclude = ['date', 'close', 'daily_return']
    features = [col for col in processed_data.columns if col not in exclude]
    X = processed_data[features]
    y = processed_data['close']
    
    # Scale features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train model
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        min_samples_split=3,
        random_state=42,
        loss='huber'
    )
    model.fit(X_scaled, y)
    
    # Evaluate
    y_pred = model.predict(X_scaled)
    mae = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    print(f"Model trained successfully (MAE: {mae:.2f}, RMSE: {rmse:.2f})")
    
    # Save model with metadata
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump({
            'model': model,
            'scaler': scaler,
            'features': features,
            'last_date': processed_data['date'].iloc[-1],
            'last_close': float(processed_data['close'].iloc[-1]),
            'last_values': processed_data.iloc[-1].to_dict()
        }, f)
    
    return model

def predict_future_price(future_date):
    """Make prediction for future date"""
    ensure_directories()
    
    # Validate inputs
    try:
        future_date = pd.to_datetime(future_date)
    except:
        print("Error: Invalid date format. Use YYYY-MM-DD")
        return None
    
    # Check for model
    if not os.path.exists(MODEL_FILE):
        print("Error: Model not found. Please train first (option 1)")
        return None
    
    # Load model
    try:
        with open(MODEL_FILE, 'rb') as f:
            model_data = pickle.load(f)
    except Exception as e:
        print(f"Error loading model: {e}")
        return None
    
    # Load historical data
    data = load_data()
    if data is None:
        return None
    
    # Prepare features
    processed_data = preprocess_data(data)
    if len(processed_data) == 0:
        print("Error: No valid data for prediction")
        return None
    
    # Calculate days ahead
    days_ahead = (future_date - model_data['last_date']).days
    if days_ahead <= 0:
        print("Error: Date must be after last training date")
        return None
    
    # Prepare prediction row
    last_row = model_data['last_values']
    pred_row = last_row.copy()
    
    # Update date features
    pred_row['date'] = future_date
    pred_row['day'] = future_date.day
    pred_row['month'] = future_date.month
    pred_row['year'] = future_date.year
    pred_row['day_of_week'] = future_date.weekday()
    pred_row['day_of_year'] = future_date.dayofyear
    
    # Update lag features (shift existing values)
    for lag in [1, 2, 3, 5, 7, 10, 14, 20, 30]:
        if f'lag_{lag}' in pred_row:
            if lag == 1:
                pred_row[f'lag_{lag}'] = model_data['last_close']
            else:
                pred_row[f'lag_{lag}'] = pred_row.get(f'lag_{lag-1}', model_data['last_close'])
    
    # Calculate trends
    close_prices = processed_data['close'].values
    trends = calculate_trend_indicators(close_prices)
    for k, v in trends.items():
        pred_row[k] = v
    
    # Prepare features for prediction
    features = model_data['features']
    X_pred = np.array([pred_row.get(f, 0) for f in features]).reshape(1, -1)
    
    # Scale and predict
    X_scaled = model_data['scaler'].transform(X_pred)
    prediction = model_data['model'].predict(X_scaled)[0]
    
    # Apply reasonable bounds
    recent_prices = processed_data['close'].iloc[-30:]
    price_range = recent_prices.max() - recent_prices.min()
    reasonable_min = model_data['last_close'] - (0.5 * price_range)
    reasonable_max = model_data['last_close'] + (0.5 * price_range)
    final_prediction = np.clip(prediction, reasonable_min, reasonable_max)
    
    # Save prediction
    prediction_data = {
        'date': future_date.strftime('%Y-%m-%d'),
        'predicted_close': float(final_prediction),
        'last_actual_close': model_data['last_close'],
        'days_ahead': days_ahead,
        'confidence_band': [
            float(final_prediction * 0.99),
            float(final_prediction * 1.01)
        ]
    }
    
    # Update predictions file
    existing = []
    if os.path.exists(PREDICTION_FILE):
        with open(PREDICTION_FILE, 'r') as f:
            existing = json.load(f)
    
    # Remove duplicate prediction if exists
    existing = [p for p in existing if p['date'] != prediction_data['date']]
    existing.append(prediction_data)
    
    with open(PREDICTION_FILE, 'w') as f:
        json.dump(existing, f, indent=2)
    
    print(f"\nPrediction for {future_date.strftime('%Y-%m-%d')}:")
    print(f"- Last Close: {model_data['last_close']:.2f}")
    print(f"- Predicted: {final_prediction:.2f}")
    print(f"- Confidence: {prediction_data['confidence_band'][0]:.2f} to {prediction_data['confidence_band'][1]:.2f}")
    
    return final_prediction

def plot_predictions():
    """Visualize historical and predicted prices"""
    data = load_data()
    if data is None:
        return
    
    # Load predictions
    predictions = []
    if os.path.exists(PREDICTION_FILE):
        with open(PREDICTION_FILE, 'r') as f:
            predictions = json.load(f)
    
    # Create plot
    plt.figure(figsize=(14, 7))
    
    # Plot historical data
    plt.plot(data['date'], data['close'], 
             label='Historical Prices', color='blue', alpha=0.7)
    
    # Plot predictions
    if predictions:
        pred_dates = [pd.to_datetime(p['date']) for p in predictions]
        pred_values = [p['predicted_close'] for p in predictions]
        last_actual = data['date'].iloc[-1]
        
        # Connect last actual to predictions
        for p in predictions:
            p_date = pd.to_datetime(p['date'])
            plt.plot([last_actual, p_date],
                    [data['close'].iloc[-1], p['predicted_close']],
                    color='red', alpha=0.3, linestyle='--')
        
        # Plot prediction points
        plt.scatter(pred_dates, pred_values,
                   color='red', s=100, label='Predictions')
        
        # Add confidence bands
        for p in predictions:
            p_date = pd.to_datetime(p['date'])
            plt.fill_between([p_date, p_date],
                            p['confidence_band'][0],
                            p['confidence_band'][1],
                            color='red', alpha=0.1)
    
    plt.title('Nifty50 Price Predictions')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def main_menu():
    """Interactive menu system"""
    ensure_directories()
    
    while True:
        print("\nNifty50 Predictor")
        print("1. Train Model")
        print("2. Make Prediction")
        print("3. View Predictions")
        print("4. Exit")
        
        choice = input("Select option (1-4): ").strip()
        
        if choice == '1':
            print("\nTraining model...")
            train_model()
        elif choice == '2':
            date = input("\nEnter prediction date (YYYY-MM-DD): ").strip()
            predict_future_price(date)
        elif choice == '3':
            print("\nGenerating visualization...")
            plot_predictions()
        elif choice == '4':
            print("Exiting...")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == '__main__':
    main_menu()