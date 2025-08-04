import os
import json
import pandas as pd
import yfinance as yf
from datetime import datetime
from dateutil.relativedelta import relativedelta

DATA_FILE = "data/nifty50_historical.json"  # Changed to JSON
TICKER = "^NSEI"  # Nifty50 ticker symbol

def ensure_directories():
    """Ensure required directories exist"""
    os.makedirs("data", exist_ok=True)

def generate_historical_data(years=10):
    """Generate/download historical Nifty50 data and save as JSON"""
    end_date = datetime.now()
    start_date = end_date - relativedelta(years=years)
    
    print(f"Downloading Nifty50 data from {start_date.date()} to {end_date.date()}...")
    
    try:
        # Download data
        data = yf.download(
            TICKER,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=True
        )
        
        # Convert to DataFrame and process
        df = pd.DataFrame(data)
        df.reset_index(inplace=True)
        df = df[['Date', 'Close']]
        df.columns = ['date', 'close']
        
        # Convert to proper types
        df['date'] = df['date'].dt.strftime('%Y-%m-%d')  # Format as string
        df['close'] = df['close'].astype(float)
        df.dropna(inplace=True)
        
        # Convert to list of records (JSON-friendly format)
        records = df.to_dict('records')
        
        # Save as JSON
        with open(DATA_FILE, 'w') as f:
            json.dump(records, f, indent=2)
        
        print(f"Successfully saved data to {DATA_FILE}")
        print("Sample data:")
        print(json.dumps(records[:5], indent=2))  # Print first 5 records
        
        return records
        
    except Exception as e:
        print(f"Error downloading data: {str(e)}")
        return None

if __name__ == '__main__':
    ensure_directories()
    try:
        years = int(input("Enter number of years of historical data to fetch (default: 10): ") or 10)
        generate_historical_data(years)
    except ValueError:
        print("Please enter a valid number of years")