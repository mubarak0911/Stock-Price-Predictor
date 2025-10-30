import yfinance as yf

def test_fetch_data(ticker_symbol, period='1y'):
    try:
        ticker = yf.Ticker(ticker_symbol)
        df = ticker.history(period=period)
        if df.empty:
            print(f"No data found for ticker {ticker_symbol} for period {period}.")
        else:
            print(f"Successfully fetched data for {ticker_symbol}. Head of data:\n{df.head()}")
        return df
    except Exception as e:
        print(f"Error fetching data for {ticker_symbol}: {e}")
        return None

if __name__ == "__main__":
    print("Testing MSFT:")
    test_fetch_data("MSFT", "1y")
    print("\nTesting a known good ticker (AAPL):")
    test_fetch_data("AAPL", "1y")
    print("\nTesting a known bad ticker (INVALIDTICKER):")
    test_fetch_data("INVALIDTICKER", "1y")