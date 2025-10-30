# Stock Price Predictor

A machine learning application that predicts stock prices based on historical data using linear regression.

## Features

- Fetch historical stock data for any ticker symbol
- Preprocess data and calculate technical indicators
- Train a linear regression model for price prediction
- Visualize historical prices and predictions
- Interactive web interface using Streamlit

## Installation

1. Clone this repository
2. Install the required dependencies:

```
pip install -r requirements.txt
```

## Usage

Run the application with:

```
streamlit run app.py
```

Then open your browser and navigate to http://localhost:8501

## How to Use

1. Enter a stock ticker symbol (e.g., AAPL, MSFT, GOOGL)
2. Select the historical data period
3. Choose the number of days to predict
4. Click "Fetch Stock Data" to retrieve historical data
5. Click "Predict" to generate price predictions

## Project Structure

- `app.py`: Main Streamlit application
- `data_collector.py`: Module for fetching stock data
- `preprocessing.py`: Data preprocessing and feature engineering
- `model.py`: Linear regression model implementation
- `visualization.py`: Functions for visualizing data and predictions

## Model Details

The prediction model uses linear regression with the following features:
- Historical closing prices
- Trading volume
- Moving averages (5, 20, and 50-day)
- Technical indicators (RSI, MACD)
- Volatility measures

## Future Improvements

- Implement more advanced models (LSTM, Random Forest, etc.)
- Add more technical indicators
- Include sentiment analysis from news and social media
- Optimize hyperparameters for better performance
- Add portfolio optimization features