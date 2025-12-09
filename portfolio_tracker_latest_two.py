#!/usr/bin/env python
# coding: utf-8

# --- Auto install missing packages ---
import subprocess
import sys

def install_if_missing(package):
    try:
        __import__(package)
    except ImportError:
        print(f"🔧 Installing missing package: {package}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# List of required packages
required_packages = ["reportlab", "yfinance", "pandas", "streamlit", "kaleido", "Pillow", "plotly"]

for pkg in required_packages:
    install_if_missing(pkg)


# --- Imports ---
import yfinance as yf
import pandas as pd
import numpy as np
import datetime as dt
import plotly.express as px
import plotly.io as pio
import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from PIL import Image
import io

# -------------------------------------------------------------
# Streamlit Page Configuration
# -------------------------------------------------------------
st.set_page_config(page_title="Indian Portfolio Tracker", layout="wide")

st.title("📈 Live Portfolio Tracker")
st.caption("Tracks your portfolio performance and compares it with Nifty 50")

# -------------------------------------------------------------
# Sidebar Inputs
# -------------------------------------------------------------
st.sidebar.header("Portfolio Input")

tickers = st.sidebar.text_area(
    "Enter stock tickers (comma separated, e.g., RELIANCE.NS, HDFCBANK.NS, INFY.NS):",
    "RELIANCE.NS, INFY.NS, HDFCBANK.NS"
).split(",")

quantities = st.sidebar.text_input(
    "Enter quantities (comma separated, e.g., 10,5,8):",
    "10,5,8"
).split(",")

tickers = [t.strip() for t in tickers if t.strip()]
quantities = [int(q) for q in quantities if q.isdigit()]

start_date = st.sidebar.date_input("Start Date", dt.date(2024, 1, 1))
end_date = st.sidebar.date_input("End Date", dt.date.today())
confidence_level = st.sidebar.slider("Confidence Level for VaR / CVaR", 0.90, 0.99, 0.95)

if len(tickers) != len(quantities):
    st.error("Please ensure tickers and quantities match in count.")
    st.stop()

# -------------------------------------------------------------
# Data Download
# -------------------------------------------------------------
data = yf.download(tickers + ["^NSEI"], start=start_date, end=end_date)['Close']
data.dropna(how='all', inplace=True)

# Portfolio value
weighted = data[tickers].mul(quantities)
portfolio_value = weighted.sum(axis=1)

# Normalized performance
portfolio_norm = portfolio_value / portfolio_value.iloc[0] * 100
nifty_norm = data['^NSEI'] / data['^NSEI'].iloc[0] * 100
compare_df = pd.DataFrame({'Portfolio': portfolio_norm, 'Nifty 50': nifty_norm})

# -------------------------------------------------------------
# Portfolio Summary
# -------------------------------------------------------------
latest_prices = data.iloc[-1][tickers]
portfolio_df = pd.DataFrame({
    'Ticker': tickers,
    'Quantity': quantities,
    'Price (₹)': latest_prices.values,
})
portfolio_df['Value (₹)'] = portfolio_df['Quantity'] * portfolio_df['Price (₹)']
total_value = portfolio_df['Value (₹)'].sum()

col1, col2 = st.columns(2)
with col1:
    st.subheader("Portfolio Summary")
    st.write(portfolio_df)
    st.metric("Total Portfolio Value (₹)", f"{total_value:,.0f}")

with col2:
    fig_pie = px.pie(portfolio_df, names='Ticker', values='Value (₹)',
                     title='Portfolio Allocation')
    st.plotly_chart(fig_pie, use_container_width=True)

# -------------------------------------------------------------
# Portfolio vs Nifty 50 Performance
# -------------------------------------------------------------
st.subheader("Portfolio vs Nifty 50 Performance")
fig_line = px.line(compare_df, title="Normalized Performance (100 = Start Value)")
st.plotly_chart(fig_line, use_container_width=True)

# -------------------------------------------------------------
# Risk & Performance Metrics
# -------------------------------------------------------------
returns = portfolio_value.pct_change().dropna()
market_returns = data['^NSEI'].pct_change().dropna()

# Align both series
returns, market_returns = returns.align(market_returns, join='inner')

# Beta & Alpha
cov_matrix = np.cov(returns, market_returns)
beta = cov_matrix[0, 1] / cov_matrix[1, 1]

portfolio_mean = returns.mean()
market_mean = market_returns.mean()
risk_free_rate = 0.06 / 252
alpha_daily = portfolio_mean - (risk_free_rate + beta * (market_mean - risk_free_rate))
alpha_annualized = alpha_daily * 252

# VaR & CVaR
VaR = np.percentile(returns, (1 - confidence_level) * 100)
CVaR = returns[returns <= VaR].mean()

# Sharpe & Sortino Ratios
sharpe_ratio = (returns.mean() - risk_free_rate) / returns.std() * np.sqrt(252)
sortino_ratio = (returns.mean() - risk_free_rate) / returns[returns < 0].std() * np.sqrt(252)

# Max Drawdown
cum_returns = (1 + returns).cumprod()
rolling_max = cum_returns.cummax()
drawdown = (cum_returns - rolling_max) / rolling_max
max_drawdown = drawdown.min()

# -------------------------------------------------------------
# Display Metrics
# -------------------------------------------------------------
st.subheader("Portfolio Risk & Performance Metrics")

metrics = {
    "Alpha (annualized)": f"{alpha_annualized:.2%}",
    "Beta": f"{beta:.2f}",
    f"VaR ({int(confidence_level*100)}%)": f"{VaR:.2%}",
    f"CVaR ({int(confidence_level*100)}%)": f"{CVaR:.2%}",
    "Sharpe Ratio": f"{sharpe_ratio:.2f}",
    "Sortino Ratio": f"{sortino_ratio:.2f}",
    "Max Drawdown": f"{max_drawdown:.2%}"
}

st.table(pd.DataFrame(metrics.items(), columns=["Metric", "Value"]))

# -------------------------------------------------------------
# Additional Charts
# -------------------------------------------------------------
fig_hist = px.histogram(returns, nbins=50, title="Portfolio Daily Return Distribution")
fig_drawdown = px.area(drawdown * 100, title="Portfolio Drawdown (%)")

col3, col4 = st.columns(2)
with col3:
    st.plotly_chart(fig_hist, use_container_width=True)
with col4:
    st.plotly_chart(fig_drawdown, use_container_width=True)

# -------------------------------------------------------------
# PDF Report Generation (with RGB fix)
# -------------------------------------------------------------
def generate_pdf_report(filename, portfolio_df, total_value, metrics, figs_dict, extra_notes=None):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    margin = 40
    y = height - margin

    # --- Header ---
    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, y, "Portfolio Analysis Report")
    c.setFont("Helvetica", 10)
    c.drawString(margin, y - 16, "Generated by: Sambit Kumar Sahoo")
    c.drawString(margin, y - 30, f"Date range: {start_date} to {end_date}")
    y -= 60

    # --- Portfolio Snapshot ---
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Portfolio Snapshot")
    y -= 16
    c.setFont("Helvetica", 10)
    c.drawString(margin, y, "Ticker")
    c.drawString(margin + 120, y, "Quantity")
    c.drawString(margin + 200, y, "Price (₹)")
    c.drawString(margin + 320, y, "Value (₹)")
    y -= 12

    for _, row in portfolio_df.iterrows():
        if y < 150:
            c.showPage()
            y = height - margin
        c.drawString(margin, y, str(row['Ticker']))
        c.drawString(margin + 120, y, str(int(row['Quantity'])))
        c.drawString(margin + 200, y, f"{row['Price (₹)']:.2f}")
        c.drawString(margin + 320, y, f"{row['Value (₹)']:.2f}")
        y -= 12

    y -= 8
    c.setFont("Helvetica-Bold", 11)
    c.drawString(margin, y, f"Total Portfolio Value (₹): {total_value:,.2f}")
    y -= 24

    # --- Key Metrics ---
    c.setFont("Helvetica-Bold", 12)
    c.drawString(margin, y, "Key Metrics")
    y -= 14
    c.setFont("Helvetica", 10)
    for k, v in metrics.items():
        if y < 150:
            c.showPage()
            y = height - margin
        c.drawString(margin, y, f"{k}:")
        c.drawString(margin + 150, y, f"{v}")
        y -= 12

    y -= 12

    # --- Colored Charts (RGB fix) ---
    for title, fig in figs_dict.items():
        if y < 300:
            c.showPage()
            y = height - margin

        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin, y, title)
        y -= 12

        img_bytes = pio.to_image(fig, format="png", width=900, height=500, scale=2)
        img_buf = io.BytesIO(img_bytes)

        # Ensure RGB conversion to preserve colors
        image = Image.open(img_buf).convert("RGB")
        rgb_buf = io.BytesIO()
        image.save(rgb_buf, format="PNG")
        rgb_buf.seek(0)

        img = ImageReader(rgb_buf)
        img_w = width - 2 * margin
        img_h = img_w * 0.5

        if y - img_h < margin:
            c.showPage()
            y = height - margin

        c.drawImage(img, margin, y - img_h, width=img_w, height=img_h, preserveAspectRatio=True)
        y -= img_h + 20

    # --- Notes Section ---
    if extra_notes:
        if y < 150:
            c.showPage()
            y = height - margin
        c.setFont("Helvetica-Bold", 12)
        c.drawString(margin, y, "Notes / Interpretation")
        y -= 14
        c.setFont("Helvetica", 10)
        text_obj = c.beginText(margin, y)
        for line in extra_notes.split("\n"):
            if text_obj.getY() < margin + 40:
                c.drawText(text_obj)
                c.showPage()
                text_obj = c.beginText(margin, height - margin)
            text_obj.textLine(line)
        c.drawText(text_obj)

    c.save()
    buffer.seek(0)
    return buffer.getvalue()

# -------------------------------------------------------------
# Prepare Figures & Generate PDF
# -------------------------------------------------------------
figs_for_pdf = {
    "Portfolio Allocation": fig_pie,
    "Normalized Performance": fig_line,
    "Return Distribution": fig_hist,
    "Drawdown Chart": fig_drawdown
}

notes = (
    f"Alpha (annualized) measures outperformance relative to Nifty 50 adjusted for risk.\n"
    f"Positive alpha indicates portfolio generated returns beyond market expectation.\n"
    f"VaR/CVaR quantify tail risks, while Sharpe and Sortino reflect risk-adjusted performance.\n"
    f"Max Drawdown shows the largest historical decline from a peak."
)

pdf_bytes = generate_pdf_report("portfolio_report.pdf", portfolio_df.reset_index(drop=True),
                                total_value, metrics, figs_for_pdf, extra_notes=notes)

st.subheader("📄 Downloadable Report")
st.download_button(
    label="⬇️ Download PDF Report",
    data=pdf_bytes,
    file_name="portfolio_report.pdf",
    mime="application/pdf"
)

st.caption("Data Source: Yahoo Finance | Built with ❤️ in Python & Streamlit by Sambit Kumar Sahoo")
