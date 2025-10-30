import matplotlib.pyplot as plt
import plotly.graph_objects as go
import pandas as pd
import numpy as np

def plot_stock_history(df, ticker):
    """
    Plot historical stock prices.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing stock data
    ticker : str
        Stock ticker symbol
        
    Returns:
    --------
    matplotlib.figure.Figure
        Figure object containing the plot
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df.index, df['Close'], label='Close Price')
    
    # Add moving averages if available
    if 'MA20' in df.columns:
        ax.plot(df.index, df['MA20'], label='20-day MA', alpha=0.7)
    if 'MA50' in df.columns:
        ax.plot(df.index, df['MA50'], label='50-day MA', alpha=0.7)
    
    ax.set_title(f'{ticker} Stock Price History')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price (USD)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig

def plot_predictions(df, future_dates, predictions, ticker):
    """
    Plot historical prices and predictions.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing historical stock data
    future_dates : list
        List of future dates for predictions
    predictions : numpy.ndarray
        Array of predicted prices
    ticker : str
        Stock ticker symbol
        
    Returns:
    --------
    matplotlib.figure.Figure
        Figure object containing the plot
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot historical data
    ax.plot(df.index, df['Close'], label='Historical Price')
    
    # Plot predictions
    ax.plot(future_dates, predictions, label='Predicted Price', linestyle='--')
    
    # Add a vertical line to separate historical data from predictions
    ax.axvline(x=df.index[-1], color='r', linestyle=':', alpha=0.5)
    
    ax.set_title(f'{ticker} Stock Price Prediction')
    ax.set_xlabel('Date')
    ax.set_ylabel('Price (USD)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig

def create_plotly_chart(df, future_dates, predictions, ticker):
    """
    Create an interactive Plotly chart with historical data and predictions.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing historical stock data
    future_dates : list
        List of future dates for predictions
    predictions : numpy.ndarray
        Array of predicted prices
    ticker : str
        Stock ticker symbol
        
    Returns:
    --------
    plotly.graph_objects.Figure
        Plotly figure object
    """
    fig = go.Figure()
    
    # Add historical data
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['Close'],
        mode='lines',
        name='Historical Price'
    ))
    
    # Add moving averages if available
    if 'MA20' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['MA20'],
            mode='lines',
            name='20-day MA',
            line=dict(dash='dot')
        ))
    
    if 'MA50' in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['MA50'],
            mode='lines',
            name='50-day MA',
            line=dict(dash='dot')
        ))
    
    # Add predictions
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=predictions,
        mode='lines',
        name='Predicted Price',
        line=dict(dash='dash', color='red')
    ))
    
    # Add a vertical line to separate historical data from predictions
    fig.add_shape(
        type="line",
        x0=df.index[-1],
        y0=0,
        x1=df.index[-1],
        y1=df['Close'].max() * 1.2,
        line=dict(color="red", width=1, dash="dot")
    )
    
    # Update layout
    fig.update_layout(
        title=f'{ticker} Stock Price Prediction',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        hovermode='x unified',
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    return fig

def plot_model_performance(y_true, y_pred):
    """
    Plot actual vs predicted values to evaluate model performance.
    
    Parameters:
    -----------
    y_true : numpy.ndarray
        True values
    y_pred : numpy.ndarray
        Predicted values
        
    Returns:
    --------
    matplotlib.figure.Figure
        Figure object containing the plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot actual vs predicted
    ax.scatter(y_true, y_pred, alpha=0.5)
    
    # Plot perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    ax.set_title('Actual vs Predicted Stock Prices')
    ax.set_xlabel('Actual Price')
    ax.set_ylabel('Predicted Price')
    ax.grid(True, alpha=0.3)
    
    return fig