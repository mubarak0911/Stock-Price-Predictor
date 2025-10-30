import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from datetime import datetime, timedelta
from data_collector import fetch_stock_data
from model import train_linear_regression_model, predict_prices, evaluate_model
from preprocessing import preprocess_data, create_features
from evaluation import calculate_metrics, plot_residuals, plot_prediction_performance
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Stock Price Predictor", layout="wide")

def main():
    st.title("Stock Price Predictor")
    st.write("Predict stock prices using historical data and machine learning")
    
    # Sidebar for user inputs
    st.sidebar.header("Settings")
    ticker = st.sidebar.text_input("Stock Ticker Symbol", "AAPL")
    
    period_options = ["1y", "2y", "5y", "10y", "max"]
    period = st.sidebar.selectbox("Historical Data Period", period_options, index=1)
    
    prediction_days = st.sidebar.slider("Days to Predict", 7, 90, 30)
    
    # Model options
    st.sidebar.header("Model Settings")
    test_size = st.sidebar.slider("Test Data Size (%)", 10, 40, 20) / 100
    
    # Fetch data button
    if st.sidebar.button("Fetch Stock Data"):
        with st.spinner("Fetching stock data..."):
            try:
                # Get stock data
                df = fetch_stock_data(ticker, period)
                
                if df is not None and not df.empty:
                    # Store data in session state
                    st.session_state.stock_data = df
                    st.session_state.ticker = ticker
                    st.success(f"Successfully fetched data for {ticker}")
                else:
                    st.error(f"Failed to fetch data for {ticker}. Please check the ticker symbol.")
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    # Predict button
    if st.sidebar.button("Predict"):
        if 'stock_data' in st.session_state:
            with st.spinner("Generating predictions..."):
                try:
                    # Preprocess data
                    df = st.session_state.stock_data.copy()
                    processed_df = preprocess_data(df)
                    
                    # Create features
                    X, y = create_features(processed_df)
                    
                    # Split data for training and testing
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, shuffle=False
                    )
                    
                    # Get test dates for evaluation
                    test_indices = X_test.index
                    
                    # Train model
                    model = train_linear_regression_model(X_train, y_train)
                    
                    # Evaluate model
                    y_pred_test = model.predict(X_test)
                    metrics = calculate_metrics(y_test, y_pred_test)
                    
                    # Store evaluation results in session state
                    st.session_state.metrics = metrics
                    st.session_state.test_dates = test_indices
                    st.session_state.y_test = y_test
                    st.session_state.y_pred_test = y_pred_test
                    
                    # Make future predictions
                    future_dates, predictions = predict_prices(model, processed_df, prediction_days)
                    
                    # Store predictions in session state
                    st.session_state.predictions = predictions
                    st.session_state.future_dates = future_dates
                    st.session_state.prediction_days = prediction_days
                    
                    st.success("Predictions generated successfully!")
                except Exception as e:
                    st.error(f"Error during prediction: {str(e)}")
        else:
            st.warning("Please fetch stock data first.")
    
    # Display data and predictions
    if 'stock_data' in st.session_state:
        display_data_and_charts()

def display_data_and_charts():
    st.header(f"Stock Data: {st.session_state.ticker}")
    
    # Display the dataframe
    st.subheader("Historical Data")
    df = st.session_state.stock_data
    st.dataframe(df.tail())
    
    # Plot historical prices
    st.subheader("Historical Price Chart")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='Close Price'))
    fig.update_layout(title=f"{st.session_state.ticker} Historical Prices",
                     xaxis_title="Date",
                     yaxis_title="Price (USD)")
    st.plotly_chart(fig, use_container_width=True)
    
    # Display predictions if available
    if 'predictions' in st.session_state:
        # Display model evaluation metrics
        if 'metrics' in st.session_state:
            st.subheader("Model Evaluation")
            
            # Create columns for metrics
            col1, col2, col3 = st.columns(3)
            
            metrics = st.session_state.metrics
            col1.metric("R² Score", f"{metrics['R2']:.4f}")
            col2.metric("RMSE", f"{metrics['RMSE']:.4f}")
            col3.metric("MAPE", f"{metrics['MAPE']:.2f}%")
            
            # Display model performance on test data
            st.subheader("Model Performance on Test Data")
            perf_fig = plot_prediction_performance(
                st.session_state.test_dates,
                st.session_state.y_test,
                st.session_state.y_pred_test
            )
            st.plotly_chart(perf_fig, use_container_width=True)
            
            # Display residual analysis
            st.subheader("Residual Analysis")
            resid_fig = plot_residuals(
                st.session_state.y_test,
                st.session_state.y_pred_test
            )
            st.plotly_chart(resid_fig, use_container_width=True)
        
        # Display price predictions
        st.subheader("Price Predictions")
        
        # Create a dataframe for predictions
        pred_df = pd.DataFrame({
            'Date': st.session_state.future_dates,
            'Predicted Price': st.session_state.predictions
        })
        st.dataframe(pred_df)
        
        # Plot predictions
        st.subheader("Prediction Chart")
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines', name='Historical Price'))
        
        # Predictions
        fig.add_trace(go.Scatter(x=pred_df['Date'], y=pred_df['Predicted Price'], 
                                mode='lines', name='Predicted Price', line=dict(dash='dash')))
        
        fig.update_layout(title=f"{st.session_state.ticker} Price Prediction for Next {st.session_state.prediction_days} Days",
                         xaxis_title="Date",
                         yaxis_title="Price (USD)")
        st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()