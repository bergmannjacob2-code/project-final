"""
Advanced DCF Valuation App with yfinance + Editable WACC Breakdown
FINA 4011/5011 Project 2

Run locally:
    pip install streamlit pandas numpy yfinance xlsxwriter
    streamlit run advanced_dcf_wacc_yfinance_app.py

For Streamlit Cloud, include this requirements.txt:
    streamlit
    pandas
    numpy
    yfinance
    xlsxwriter

Important note:
This is an educational valuation model. It is designed to be transparent and easy to replicate in Excel.
"""

import math
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st

try:
    import yfinance as yf
except ImportError:
    yf = None

# ------------------------------------------------------------
# Page setup
# ------------------------------------------------------------
st.set_page_config(
    page_title="DCF Valuation App with WACC Breakdown",
    page_icon="📊",
    layout="wide",
)

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------
def safe_float(value, default=None):
    try:
        if value is None:
            return default
        if isinstance(value, float) and math.isnan(value):
            return default
        return float(value)
    except Exception:
        return default


def pct(x):
    return f"{x * 100:,.2f}%"


def money(x):
    return f"${x:,.2f}"


def money_m(x):
    return f"${x:,.2f} M"


@st.cache_data(ttl=3600, show_spinner=False)
def get_market_context(ticker_symbol: str):
    """Pull helpful market and financial data from yfinance.

    The app uses this data to prefill a small number of editable assumptions.
    Users can still override important assumptions because yfinance data can be delayed,
    missing, or unsuitable for a specific valuation case.
    """
    ticker_symbol = (ticker_symbol or "").upper().strip()
    fallback = {
        "ticker": ticker_symbol,
        "company_name": ticker_symbol or "Manual Company",
        "sector": "Unavailable",
        "industry": "Unavailable",
        "current_price": None,
        "market_cap": None,
        "shares_outstanding": None,
        "total_debt": None,
        "cash": None,
        "beta": None,
        "revenue": None,
        "ebit_margin": None,
        "historical_revenue_df": pd.DataFrame(),
        "historical_growth_df": pd.DataFrame(),
        "risk_free_rate": None,
        "sp500_1y_return": None,
        "note": "Manual fallback mode.",
    }

    if yf is None:
        fallback["note"] = "yfinance is not installed. Add yfinance to requirements.txt, then redeploy or rerun."
        return fallback
    if not ticker_symbol:
        fallback["note"] = "Enter a ticker symbol to load market data."
        return fallback

    try:
        stock = yf.Ticker(ticker_symbol)
        try:
            info = stock.info or {}
        except Exception:
            info = {}
        try:
            fast = stock.fast_info
        except Exception:
            fast = {}

        current_price = (
            safe_float(getattr(fast, "last_price", None))
            or safe_float(info.get("currentPrice"))
            or safe_float(info.get("regularMarketPrice"))
            or safe_float(info.get("previousClose"))
        )
        market_cap = safe_float(getattr(fast, "market_cap", None)) or safe_float(info.get("marketCap"))
        shares_outstanding = safe_float(getattr(fast, "shares", None)) or safe_float(info.get("sharesOutstanding"))
        revenue = safe_float(info.get("totalRevenue"))

        historical_revenue_df = pd.DataFrame()
        historical_growth_df = pd.DataFrame()
        ebit_margin = None

        try:
            fin = stock.financials
            if fin is not None and not fin.empty:
                revenue_row = None
                for row_name in ["Total Revenue", "Operating Revenue"]:
                    if row_name in fin.index:
                        revenue_row = fin.loc[row_name]
                        break
                if revenue_row is not None:
                    historical_revenue_df = revenue_row.dropna().sort_index().reset_index()
                    historical_revenue_df.columns = ["Fiscal Year", "Revenue"]
                    historical_revenue_df["Fiscal Year"] = pd.to_datetime(historical_revenue_df["Fiscal Year"]).dt.year
                    historical_revenue_df["Revenue ($M)"] = historical_revenue_df["Revenue"] / 1_000_000
                    historical_revenue_df = historical_revenue_df[["Fiscal Year", "Revenue ($M)"]]
                    historical_revenue_df = historical_revenue_df.sort_values("Fiscal Year")
                    if revenue is None and not historical_revenue_df.empty:
                        revenue = historical_revenue_df["Revenue ($M)"].iloc[-1] * 1_000_000
                    historical_growth_df = historical_revenue_df.copy()
                    historical_growth_df["Revenue Growth"] = historical_growth_df["Revenue ($M)"].pct_change()
                    historical_growth_df = historical_growth_df.dropna()

                if "EBIT" in fin.index and revenue_row is not None:
                    recent_ebit = safe_float(fin.loc["EBIT"].dropna().iloc[0])
                    recent_rev = safe_float(revenue_row.dropna().iloc[0])
                    if recent_ebit is not None and recent_rev and recent_rev != 0:
                        ebit_margin = recent_ebit / recent_rev
                elif "Operating Income" in fin.index and revenue_row is not None:
                    recent_ebit = safe_float(fin.loc["Operating Income"].dropna().iloc[0])
                    recent_rev = safe_float(revenue_row.dropna().iloc[0])
                    if recent_ebit is not None and recent_rev and recent_rev != 0:
                        ebit_margin = recent_ebit / recent_rev
        except Exception:
            pass

        # Pull a current 10-year Treasury proxy from ^TNX. yfinance quotes ^TNX in percent units.
        risk_free_rate = None
        try:
            tnx = yf.Ticker("^TNX")
            tnx_hist = tnx.history(period="5d")
            if tnx_hist is not None and not tnx_hist.empty:
                risk_free_rate = safe_float(tnx_hist["Close"].dropna().iloc[-1]) / 100
        except Exception:
            pass

        # Pull recent S&P 500 return as context only. Do not use as the long-run expected market return automatically.
        sp500_1y_return = None
        try:
            sp = yf.Ticker("^GSPC")
            sp_hist = sp.history(period="1y")
            if sp_hist is not None and len(sp_hist) > 2:
                start = safe_float(sp_hist["Close"].dropna().iloc[0])
                end = safe_float(sp_hist["Close"].dropna().iloc[-1])
                if start and end:
                    sp500_1y_return = (end / start) - 1
        except Exception:
            pass

        missing = []
        for label, val in [
            ("price", current_price),
            ("shares", shares_outstanding),
            ("revenue", revenue),
            ("beta", info.get("beta")),
        ]:
            if val is None:
                missing.append(label)

        return {
            "ticker": ticker_symbol,
            "company_name": info.get("longName") or info.get("shortName") or ticker_symbol,
            "sector": info.get("sector", "Unavailable"),
            "industry": info.get("industry", "Unavailable"),
            "current_price": current_price,
            "market_cap": market_cap,
            "shares_outstanding": shares_outstanding,
            "total_debt": safe_float(info.get("totalDebt")),
            "cash": safe_float(info.get("totalCash")),
            "beta": safe_float(info.get("beta")),
            "revenue": revenue,
            "ebit_margin": ebit_margin,
            "historical_revenue_df": historical_revenue_df,
            "historical_growth_df": historical_growth_df,
            "risk_free_rate": risk_free_rate,
            "sp500_1y_return": sp500_1y_return,
            "note": "Loaded from yfinance." + (f" Missing: {', '.join(missing)}." if missing else ""),
        }
    except Exception as exc:
        fallback["note"] = f"Unable to load yfinance data for {ticker_symbol}. Use manual inputs. Error: {exc}"
        return fallback


def calculate_wacc(
    current_market_price,
    shares_m,
    debt_m,
    cash_m,
    beta,
    risk_free_rate,
    expected_market_return,
    pre_tax_cost_of_debt,
    tax_rate,
):
    market_equity_m = current_market_price * shares_m
    net_debt_m = max(debt_m - cash_m, 0)
    invested_capital_m = market_equity_m + net_debt_m

    if invested_capital_m <= 0:
        weight_equity = 1.0
        weight_debt = 0.0
    else:
        weight_equity = market_equity_m / invested_capital_m
        weight_debt = net_debt_m / invested_capital_m

    equity_risk_premium = expected_market_return - risk_free_rate
    cost_of_equity = risk_free_rate + beta * equity_risk_premium
    after_tax_cost_of_debt = pre_tax_cost_of_debt * (1 - tax_rate)
    wacc = (weight_equity * cost_of_equity) + (weight_debt * after_tax_cost_of_debt)

    return {
        "Market Value of Equity ($M)": market_equity_m,
        "Net Debt Used in Capital Structure ($M)": net_debt_m,
        "Equity Weight": weight_equity,
        "Debt Weight": weight_debt,
        "Risk-Free Rate": risk_free_rate,
        "Beta": beta,
        "Expected Market Return": expected_market_return,
        "Equity Risk Premium": equity_risk_premium,
        "Cost of Equity (CAPM)": cost_of_equity,
        "Pre-Tax Cost of Debt": pre_tax_cost_of_debt,
        "Tax Rate": tax_rate,
        "After-Tax Cost of Debt": after_tax_cost_of_debt,
        "WACC": wacc,
    }


def build_dcf_projection(
    current_revenue_m,
    projection_years,
    growth_rates,
    ebit_margin,
    tax_rate,
    depreciation_pct_revenue,
    capex_pct_revenue,
    nwc_pct_revenue_growth,
    wacc,
    terminal_growth,
    debt_m,
    cash_m,
    shares_m,
):
    if wacc <= terminal_growth:
        raise ValueError("WACC must be greater than the terminal growth rate.")
    if shares_m <= 0:
        raise ValueError("Shares outstanding must be greater than zero.")

    rows = []
    prior_revenue = current_revenue_m

    for year in range(1, projection_years + 1):
        growth = growth_rates[year - 1]
        revenue = prior_revenue * (1 + growth)
        revenue_change = revenue - prior_revenue
        ebit = revenue * ebit_margin
        taxes = ebit * tax_rate
        nopat = ebit - taxes
        depreciation = revenue * depreciation_pct_revenue
        capex = revenue * capex_pct_revenue
        change_in_nwc = revenue_change * nwc_pct_revenue_growth
        fcf = nopat + depreciation - capex - change_in_nwc
        discount_factor = 1 / ((1 + wacc) ** year)
        pv_fcf = fcf * discount_factor

        rows.append({
            "Year": year,
            "Revenue Growth": growth,
            "Revenue": revenue,
            "EBIT": ebit,
            "Taxes": taxes,
            "NOPAT": nopat,
            "Depreciation": depreciation,
            "Capital Expenditures": capex,
            "Change in NWC": change_in_nwc,
            "Free Cash Flow": fcf,
            "Discount Factor": discount_factor,
            "PV of FCF": pv_fcf,
        })
        prior_revenue = revenue

    dcf_df = pd.DataFrame(rows)
    final_fcf = dcf_df["Free Cash Flow"].iloc[-1]
    terminal_value = final_fcf * (1 + terminal_growth) / (wacc - terminal_growth)
    pv_terminal_value = terminal_value / ((1 + wacc) ** projection_years)
    pv_projected_fcf = dcf_df["PV of FCF"].sum()
    enterprise_value = pv_projected_fcf + pv_terminal_value
    equity_value = enterprise_value - debt_m + cash_m
    intrinsic_value_per_share = equity_value / shares_m

    summary = {
        "PV of Projected FCF": pv_projected_fcf,
        "Terminal Value": terminal_value,
        "PV of Terminal Value": pv_terminal_value,
        "Enterprise Value": enterprise_value,
        "Less: Debt": debt_m,
        "Add: Cash": cash_m,
        "Equity Value": equity_value,
        "Intrinsic Value per Share": intrinsic_value_per_share,
    }
    return dcf_df, summary


def make_excel_file(assumptions_df, wacc_df, dcf_df, summary_df):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        assumptions_df.to_excel(writer, sheet_name="Assumptions", index=False)
        wacc_df.to_excel(writer, sheet_name="WACC Breakdown", index=False)
        dcf_df.to_excel(writer, sheet_name="DCF Projection", index=False)
        summary_df.to_excel(writer, sheet_name="Valuation Output", index=False)

        workbook = writer.book
        header_fmt = workbook.add_format({"bold": True, "bg_color": "#D9EAF7", "border": 1})
        money_fmt = workbook.add_format({"num_format": "$#,##0.00"})
        pct_fmt = workbook.add_format({"num_format": "0.00%"})

        for sheet in ["Assumptions", "WACC Breakdown", "DCF Projection", "Valuation Output"]:
            ws = writer.sheets[sheet]
            ws.set_row(0, None, header_fmt)
            ws.set_column(0, 0, 32)
            ws.set_column(1, 12, 18)

        dcf_ws = writer.sheets["DCF Projection"]
        dcf_ws.set_column(1, 1, 16, pct_fmt)
        for col in range(2, 10):
            dcf_ws.set_column(col, col, 18, money_fmt)
        dcf_ws.set_column(10, 10, 16)
        dcf_ws.set_column(11, 11, 18, money_fmt)

    output.seek(0)
    return output.getvalue()


# ------------------------------------------------------------
# App header
# ------------------------------------------------------------
st.title("📊 DCF Valuation App with Editable WACC Breakdown")
st.caption("Uses yfinance for helpful market data, then lets the user edit the assumptions that actually drive the valuation.")

with st.expander("How to use this app", expanded=True):
    st.markdown(
        """
        **Goal:** Estimate a stock's intrinsic value using a discounted cash flow model and compare it to the current market price.  

        **Basic workflow:**
        1. Enter a stock ticker and load market data.
        2. Review the historical revenue and market context shown on the page.
        3. Edit the assumptions above: company data, growth forecast, operating assumptions, and WACC inputs.
        4. Read the WACC breakdown, DCF projection, valuation result, and sensitivity table.
        5. Download the Excel file to replicate and validate the app's output.

        **Important:** yfinance data is helpful, but it should not be blindly trusted. The app keeps the most important inputs editable so the user can fix missing or unrealistic values.
        """
    )

# ------------------------------------------------------------
# Market data load
# ------------------------------------------------------------
col_a, col_b = st.columns([1, 2])
with col_a:
    ticker_input = st.text_input("Ticker", value="AAPL", help="Examples: AAPL, MSFT, NVDA, TSLA").upper().strip()
    load_button = st.button("Load / Refresh Market Data")

if "market_context" not in st.session_state:
    st.session_state.market_context = get_market_context("AAPL")

if load_button:
    with st.spinner(f"Loading {ticker_input} from yfinance..."):
        st.session_state.market_context = get_market_context(ticker_input)

market = st.session_state.market_context
with col_b:
    if "Loaded" in market.get("note", ""):
        st.success(market["note"])
    else:
        st.warning(market.get("note", "Manual fallback mode."))

st.subheader(f"Company Overview: {market.get('company_name', ticker_input)}")
st.write(f"**Sector:** {market.get('sector', 'Unavailable')} | **Industry:** {market.get('industry', 'Unavailable')}")

metric_cols = st.columns(5)
metric_cols[0].metric("Market Price", "Manual" if market.get("current_price") is None else money(market["current_price"]))
metric_cols[1].metric("Market Cap", "Manual" if market.get("market_cap") is None else money(market["market_cap"]))
metric_cols[2].metric("Shares", "Manual" if market.get("shares_outstanding") is None else f"{market['shares_outstanding'] / 1_000_000:,.2f} M")
metric_cols[3].metric("Beta", "Manual" if market.get("beta") is None else f"{market['beta']:,.2f}")
metric_cols[4].metric("10Y Treasury Proxy", "Manual" if market.get("risk_free_rate") is None else pct(market["risk_free_rate"]))

# ------------------------------------------------------------
# Historical info and market context
# ------------------------------------------------------------
st.header("1. Historical Information and Market Context")
left_hist, right_hist = st.columns(2)

with left_hist:
    st.subheader("Historical Revenue")
    hist_rev = market.get("historical_revenue_df", pd.DataFrame())
    if hist_rev is not None and not hist_rev.empty:
        chart_df = hist_rev.set_index("Fiscal Year")
        st.line_chart(chart_df[["Revenue ($M)"]])
        shown = hist_rev.copy()
        shown["Revenue ($M)"] = shown["Revenue ($M)"].map(lambda x: f"${x:,.2f}")
        st.dataframe(shown, use_container_width=True)
    else:
        st.info("Historical revenue was not available from yfinance for this ticker. Use your own revenue assumption above.")

with right_hist:
    st.subheader("Revenue Growth Context")
    hist_growth = market.get("historical_growth_df", pd.DataFrame())
    if hist_growth is not None and not hist_growth.empty:
        growth_display = hist_growth.copy()
        avg_growth = growth_display["Revenue Growth"].mean()
        latest_growth = growth_display["Revenue Growth"].iloc[-1]
        st.metric("Average Historical Revenue Growth", pct(avg_growth))
        st.metric("Most Recent Historical Revenue Growth", pct(latest_growth))
        growth_display["Revenue Growth"] = growth_display["Revenue Growth"].map(lambda x: pct(x))
        growth_display["Revenue ($M)"] = growth_display["Revenue ($M)"].map(lambda x: f"${x:,.2f}")
        st.dataframe(growth_display, use_container_width=True)
    else:
        avg_growth = 0.06
        latest_growth = 0.06
        st.info("Historical growth was not available. The app will use a simple default starting point.")

with st.expander("What the market context means"):
    st.markdown(
        """
        - **Historical revenue growth** helps you choose a reasonable forward revenue growth assumption. A company that has grown revenue quickly may not be able to keep growing at the same rate forever.
        - **Beta** measures how sensitive the stock has been to the overall market. A beta above 1 usually means more market risk; below 1 usually means less market risk.
        - **Risk-free rate** is commonly approximated with the U.S. 10-year Treasury yield. In CAPM, it is the base return investors could theoretically earn without taking equity risk.
        - **Expected market return** is not the same as last year's S&P 500 return. The app shows the recent return as context, but the long-run expected market return should be a user assumption.
        """
    )

if market.get("sp500_1y_return") is not None:
    st.caption(f"Recent S&P 500 1-year return from yfinance: {pct(market['sp500_1y_return'])}. This is context only, not automatically used as the expected market return.")

# ------------------------------------------------------------
# Main-page editable assumptions (no main page)
# ------------------------------------------------------------
st.header("2. Editable Valuation Inputs")
st.write("These assumptions directly drive the DCF model. yfinance data is used as a starting point, and every key input can be reviewed and edited below.")

# Defaults from yfinance / fallback
revenue_default = (market.get("revenue") or 1_000_000_000) / 1_000_000
price_default = market.get("current_price") or 50.0
shares_default = (market.get("shares_outstanding") or 100_000_000) / 1_000_000
debt_default = (market.get("total_debt") or 0) / 1_000_000
cash_default = (market.get("cash") or 0) / 1_000_000
beta_default = market.get("beta") or 1.00
rf_default = market.get("risk_free_rate") or 0.0425
ebit_margin_default = market.get("ebit_margin")
if ebit_margin_default is None or ebit_margin_default <= 0 or ebit_margin_default > 1:
    ebit_margin_default = 0.20

with st.expander("A. Company Data", expanded=True):
    st.markdown("These inputs describe the company today. They are used to forecast cash flows, calculate market value of equity, and bridge from enterprise value to equity value.")
    c1, c2, c3 = st.columns(3)
    with c1:
        current_revenue_m = st.number_input("Current Revenue ($M)", min_value=0.01, value=float(revenue_default), step=100.0, help="Most recent annual revenue. yfinance may prefill this, but it can be edited.")
        current_price = st.number_input("Current Market Price / Share", min_value=0.01, value=float(price_default), step=1.0, help="Used to compare market price to intrinsic value and to calculate market value of equity in WACC.")
    with c2:
        shares_m = st.number_input("Shares Outstanding (M)", min_value=0.01, value=float(shares_default), step=10.0, help="Diluted shares outstanding are usually best for valuation.")
        debt_m = st.number_input("Debt ($M)", min_value=0.0, value=float(debt_default), step=100.0, help="Total debt. Used to bridge enterprise value to equity value.")
    with c3:
        cash_m = st.number_input("Cash ($M)", min_value=0.0, value=float(cash_default), step=100.0, help="Cash and equivalents. Added back when moving from enterprise value to equity value.")
        st.info("All dollar amounts in the model are entered in millions, except market price per share.")

with st.expander("B. Revenue Growth Forecast", expanded=True):
    st.markdown("Revenue growth is one of the largest DCF drivers. Use the historical growth section above as context, then choose a forecast you can explain.")
    g1, g2 = st.columns([1, 2])
    with g1:
        projection_years = st.slider("Projection Years", min_value=3, max_value=10, value=5)
        growth_method = st.radio("Growth Forecast Method", ["Use one growth rate", "Fade from high growth to stable growth", "Custom yearly growth"], help="Historical data above can help guide this input.")
    with g2:
        if growth_method == "Use one growth rate":
            default_growth = safe_float(avg_growth, 0.06)
            growth_rate = st.number_input("Annual Revenue Growth (%)", value=float(default_growth * 100), step=0.5) / 100
            growth_rates = [growth_rate] * projection_years
        elif growth_method == "Fade from high growth to stable growth":
            default_start = safe_float(latest_growth, 0.08)
            year_1_growth = st.number_input("Year 1 Revenue Growth (%)", value=float(default_start * 100), step=0.5) / 100
            final_growth = st.number_input("Final Forecast Year Growth (%)", value=3.0, step=0.5) / 100
            growth_rates = list(np.linspace(year_1_growth, final_growth, projection_years))
        else:
            st.write("Enter a separate growth rate for each forecast year.")
            growth_rates = []
            custom_cols = st.columns(min(projection_years, 5))
            for i in range(1, projection_years + 1):
                with custom_cols[(i - 1) % len(custom_cols)]:
                    g = st.number_input(f"Year {i} Growth (%)", value=6.0, step=0.5, key=f"year_growth_{i}") / 100
                    growth_rates.append(g)
    st.dataframe(pd.DataFrame({"Year": list(range(1, projection_years + 1)), "Revenue Growth": [pct(g) for g in growth_rates]}), use_container_width=True)

with st.expander("C. Operating Assumptions", expanded=True):
    st.markdown("These assumptions convert revenue into free cash flow. The app only asks for inputs that materially affect valuation.")
    o1, o2, o3 = st.columns(3)
    with o1:
        ebit_margin = st.number_input("EBIT Margin (%)", value=float(ebit_margin_default * 100), step=0.5, help="EBIT margin = operating income divided by revenue.") / 100
        tax_rate = st.number_input("Tax Rate (%)", value=21.0, step=0.5, help="Effective tax rate applied to EBIT to calculate NOPAT.") / 100
    with o2:
        dep_pct_rev = st.number_input("Depreciation as % of Revenue", value=3.0, step=0.25, help="Added back because depreciation is non-cash.") / 100
        capex_pct_rev = st.number_input("Capital Expenditures as % of Revenue", value=4.0, step=0.25, help="Subtracted because CapEx is a cash investment back into the business.") / 100
    with o3:
        nwc_pct_growth = st.number_input("NWC Investment as % of Revenue Growth", value=10.0, step=0.5, help="Extra working capital needed as revenue grows.") / 100
        st.info("FCF = NOPAT + Depreciation − CapEx − Change in Net Working Capital")

with st.expander("D. WACC / CAPM Inputs", expanded=True):
    st.markdown("WACC is the discount rate used in the DCF. CAPM inputs stay editable while yfinance provides useful starting values.")
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        beta = st.number_input("Beta", value=float(beta_default), step=0.05, help="Risk measure used in CAPM. yfinance may prefill this.")
    with w2:
        risk_free_rate = st.number_input("Risk-Free Rate (%)", value=float(rf_default * 100), step=0.10, help="Commonly approximated with the U.S. 10-year Treasury yield.") / 100
    with w3:
        expected_market_return = st.number_input("Expected Market Return (%)", value=9.50, step=0.25, help="Long-run expected return for the market portfolio. This is an assumption.") / 100
    with w4:
        pre_tax_cost_debt = st.number_input("Pre-Tax Cost of Debt (%)", value=5.50, step=0.25, help="Estimated interest rate the company pays on debt before tax benefit.") / 100
    st.caption("CAPM formula: Cost of Equity = Risk-Free Rate + Beta × (Expected Market Return − Risk-Free Rate)")

with st.expander("E. Terminal Value", expanded=True):
    st.markdown("Terminal value estimates the value of free cash flows after the explicit forecast period. The terminal growth rate should usually be conservative and lower than WACC.")
    terminal_growth = st.number_input("Terminal Growth Rate (%)", value=2.50, step=0.25, help="Long-run FCF growth after the forecast period. Usually should be below WACC and near long-run GDP/inflation growth.") / 100

# ------------------------------------------------------------
# WACC + DCF calculations
# ------------------------------------------------------------
wacc_breakdown = calculate_wacc(
    current_market_price=current_price,
    shares_m=shares_m,
    debt_m=debt_m,
    cash_m=cash_m,
    beta=beta,
    risk_free_rate=risk_free_rate,
    expected_market_return=expected_market_return,
    pre_tax_cost_of_debt=pre_tax_cost_debt,
    tax_rate=tax_rate,
)
wacc = wacc_breakdown["WACC"]

try:
    dcf_df, summary = build_dcf_projection(
        current_revenue_m=current_revenue_m,
        projection_years=projection_years,
        growth_rates=growth_rates,
        ebit_margin=ebit_margin,
        tax_rate=tax_rate,
        depreciation_pct_revenue=dep_pct_rev,
        capex_pct_revenue=capex_pct_rev,
        nwc_pct_revenue_growth=nwc_pct_growth,
        wacc=wacc,
        terminal_growth=terminal_growth,
        debt_m=debt_m,
        cash_m=cash_m,
        shares_m=shares_m,
    )

    intrinsic_value = summary["Intrinsic Value per Share"]
    upside_downside = (intrinsic_value / current_price) - 1

    # ------------------------------------------------------------
    # WACC explanation and breakdown
    # ------------------------------------------------------------
    st.header("3. WACC Breakdown")
    st.markdown(
        """
        **WACC** is the discount rate used in the DCF. It represents the company's blended required return from equity investors and debt lenders.  

        **Cost of Equity uses CAPM:**  
        Cost of Equity = Risk-Free Rate + Beta × (Expected Market Return − Risk-Free Rate)  

        **After-Tax Cost of Debt:**  
        Cost of Debt × (1 − Tax Rate). Debt gets a tax adjustment because interest expense is generally tax-deductible.
        """
    )

    wacc_rows = []
    for key, value in wacc_breakdown.items():
        if "($M)" in key:
            shown_value = money_m(value)
        elif key in ["Beta"]:
            shown_value = f"{value:,.2f}"
        else:
            shown_value = pct(value)
        wacc_rows.append({"WACC Component": key, "Value": shown_value})
    st.dataframe(pd.DataFrame(wacc_rows), use_container_width=True)
    st.metric("Calculated WACC Used in DCF", pct(wacc))

    # ------------------------------------------------------------
    # Valuation summary
    # ------------------------------------------------------------
    st.header("4. DCF Valuation Summary")
    cols = st.columns(4)
    cols[0].metric("Intrinsic Value / Share", money(intrinsic_value))
    cols[1].metric("Current Market Price", money(current_price))
    cols[2].metric("Upside / Downside", pct(upside_downside))
    cols[3].metric("Conclusion", "Undervalued" if upside_downside > 0 else "Overvalued")

    if upside_downside > 0.15:
        st.success("Under these assumptions, the stock appears meaningfully undervalued.")
    elif upside_downside < -0.15:
        st.error("Under these assumptions, the stock appears meaningfully overvalued.")
    else:
        st.warning("Under these assumptions, the stock appears close to fair value.")

    with st.expander("DCF method explanation", expanded=True):
        st.markdown(
            """
            **Step 1: Forecast revenue.** Revenue grows each year based on the growth assumptions selected above.  
            **Step 2: Estimate EBIT.** EBIT = Revenue × EBIT Margin.  
            **Step 3: Calculate NOPAT.** NOPAT = EBIT × (1 − Tax Rate).  
            **Step 4: Calculate Free Cash Flow.** FCF = NOPAT + Depreciation − CapEx − Change in Net Working Capital.  
            **Step 5: Discount FCF.** Each year's FCF is discounted back to today using WACC.  
            **Step 6: Add terminal value.** Terminal value estimates the value of cash flows after the explicit forecast period.  
            **Step 7: Bridge to equity value.** Enterprise Value − Debt + Cash = Equity Value.  
            **Step 8: Divide by shares.** Equity Value ÷ Shares Outstanding = Intrinsic Value per Share.
            """
        )

    summary_df = pd.DataFrame({
        "Valuation Output": list(summary.keys()),
        "Value": list(summary.values()),
    })
    display_summary = summary_df.copy()
    display_summary["Value"] = display_summary["Value"].map(lambda x: money_m(x) if abs(x) > 100 else money(x))
    st.dataframe(display_summary, use_container_width=True)

    # ------------------------------------------------------------
    # DCF table + charts
    # ------------------------------------------------------------
    st.header("5. DCF Projection Table")
    display_dcf = dcf_df.copy()
    display_dcf["Revenue Growth"] = display_dcf["Revenue Growth"].map(pct)
    display_dcf["Discount Factor"] = display_dcf["Discount Factor"].map(lambda x: f"{x:,.4f}")
    for col in ["Revenue", "EBIT", "Taxes", "NOPAT", "Depreciation", "Capital Expenditures", "Change in NWC", "Free Cash Flow", "PV of FCF"]:
        display_dcf[col] = display_dcf[col].map(money_m)
    st.dataframe(display_dcf, use_container_width=True)

    chart_l, chart_r = st.columns(2)
    chart_data = dcf_df.set_index("Year")
    with chart_l:
        st.subheader("Revenue Forecast")
        st.line_chart(chart_data[["Revenue"]])
    with chart_r:
        st.subheader("Free Cash Flow Forecast")
        st.bar_chart(chart_data[["Free Cash Flow"]])

    # ------------------------------------------------------------
    # Sensitivity analysis
    # ------------------------------------------------------------
    st.header("6. Sensitivity Analysis")
    st.write("This shows how sensitive intrinsic value per share is to the two most important long-term assumptions: WACC and terminal growth.")

    wacc_values = np.array([wacc - 0.02, wacc - 0.01, wacc, wacc + 0.01, wacc + 0.02])
    tg_values = np.array([terminal_growth - 0.01, terminal_growth - 0.005, terminal_growth, terminal_growth + 0.005, terminal_growth + 0.01])
    wacc_values = np.maximum(wacc_values, 0.001)
    tg_values = np.maximum(tg_values, -0.05)

    sensitivity = pd.DataFrame(index=[pct(x) for x in tg_values], columns=[pct(x) for x in wacc_values])
    for tg in tg_values:
        for wa in wacc_values:
            if wa <= tg:
                sensitivity.loc[pct(tg), pct(wa)] = "N/A"
            else:
                _, temp_summary = build_dcf_projection(
                    current_revenue_m,
                    projection_years,
                    growth_rates,
                    ebit_margin,
                    tax_rate,
                    dep_pct_rev,
                    capex_pct_rev,
                    nwc_pct_growth,
                    wa,
                    tg,
                    debt_m,
                    cash_m,
                    shares_m,
                )
                sensitivity.loc[pct(tg), pct(wa)] = money(temp_summary["Intrinsic Value per Share"])
    st.dataframe(sensitivity, use_container_width=True)
    st.caption("Rows = terminal growth. Columns = WACC.")

    # ------------------------------------------------------------
    # Assumptions + download
    # ------------------------------------------------------------
    st.header("7. Assumptions and Excel Replication")

    assumptions = {
        "Ticker": ticker_input,
        "Company": market.get("company_name"),
        "Date Generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Current Revenue ($M)": current_revenue_m,
        "Current Price / Share": current_price,
        "Shares Outstanding (M)": shares_m,
        "Debt ($M)": debt_m,
        "Cash ($M)": cash_m,
        "Projection Years": projection_years,
        "Growth Method": growth_method,
        "Growth Rates": ", ".join([pct(g) for g in growth_rates]),
        "EBIT Margin": pct(ebit_margin),
        "Tax Rate": pct(tax_rate),
        "Depreciation / Revenue": pct(dep_pct_rev),
        "CapEx / Revenue": pct(capex_pct_rev),
        "NWC Investment / Revenue Growth": pct(nwc_pct_growth),
        "Risk-Free Rate": pct(risk_free_rate),
        "Beta": beta,
        "Expected Market Return": pct(expected_market_return),
        "Pre-Tax Cost of Debt": pct(pre_tax_cost_debt),
        "Calculated WACC": pct(wacc),
        "Terminal Growth Rate": pct(terminal_growth),
    }
    assumptions_df = pd.DataFrame(list(assumptions.items()), columns=["Assumption", "Value"])
    st.dataframe(assumptions_df, use_container_width=True)

    # Raw numeric sheets for Excel replication
    wacc_numeric_df = pd.DataFrame(list(wacc_breakdown.items()), columns=["WACC Component", "Value"])
    excel_bytes = make_excel_file(assumptions_df, wacc_numeric_df, dcf_df, summary_df)
    st.download_button(
        "Download Excel Replication Workbook",
        data=excel_bytes,
        file_name=f"{ticker_input}_DCF_WACC_replication.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

except ValueError as exc:
    st.error(str(exc))
    st.info("Adjust the WACC or terminal growth assumptions above. WACC must be higher than terminal growth.")
except Exception as exc:
    st.error("The model could not calculate the valuation.")
    st.write(exc)

# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------
st.divider()
st.caption("Educational model only. Not investment advice. The output depends heavily on the assumptions entered by the user.")
