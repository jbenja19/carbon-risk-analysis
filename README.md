# EU ETS Carbon Market Volatility & Risk Analysis

[![Live Presentation](https://img.shields.io/badge/Live_Presentation-View_Now-blue?style=for-the-badge&logo=netlify)](https://financial-environmental-risk.netlify.app/)

👉 **[Click here to view the Interactive Web Presentation](https://financial-environmental-risk.netlify.app/)**

## Project Overview
This repository contains an advanced econometric analysis of the European Union Emissions Trading System (EU ETS) carbon prices. The primary objective is to model conditional volatility and assess "tail risk" (Black Swan events) using a **GARCH(1,1)** framework paired with a **Student's t-distribution** and **Filtered Historical Simulation (FHS)**. 

Understanding carbon market volatility is a critical component of **Sustainable Finance**. By accurately quantifying the Value at Risk (VaR) and Conditional Value at Risk (CVaR) of carbon allowances, green investment funds and policymakers can better hedge against regulatory shocks and price instability during the transition to a green economy.

## Methodology
The analysis avoids simplistic assumptions (like normally distributed returns) and follows a rigorous econometric pipeline:

1. **Stationarity Testing:** Logarithmic returns were evaluated using the Augmented Dickey-Fuller (ADF) test, confirming stationarity ($p$-value $\approx 1.32e-29$).
2. **ARCH Effects Detection:** Engle’s Lagrange Multiplier (LM) test strongly rejected the null hypothesis of homoscedasticity, confirming the presence of volatility clustering.
3. **Model Selection:** Multiple GARCH(p,q) specifications were fitted. The **GARCH(1,1)** model minimized the Akaike Information Criterion (AIC), proving to be the most robust and parsimonious model.
4. **Heavy Tails (Black Swans):** A test of moments revealed a kurtosis of **6.21** (leptokurtic distribution) and a negative skew (-0.58). To prevent underestimating tail risk, the model was fitted using a **Student's t-distribution**.
5. **Risk Metrics (VaR & CVaR):** 
   - **Filtered Historical Simulation (FHS)** was utilized to calculate the dynamic 95% Carbon VaR.
   - Empirical exceedance rates hit **4.92%** (remarkably close to the expected 5.00%).
   - The Expected Shortfall (CVaR) averaged **-3.99%**, capturing the true magnitude of extreme market crashes.

## Technologies Used
* **Python 3** (Pandas, NumPy)
* **Econometrics:** `arch`, `statsmodels`, `scipy`
* **Data Fetching:** `yfinance` (Using $KRBN as a global compliance carbon proxy)
* **Visualization:** `matplotlib`

## Key Findings
Assuming a normal distribution in carbon markets severely underestimates risk. By transitioning to an FHS approach, the CVaR correctly accounted for the fat-tailed nature of climate policy shocks, providing a more realistic risk assessment for institutional investors managing ESG portfolios.

## How to Run
1. Clone the repository.
2. Install the required dependencies: `pip install -r requirements.txt`
3. Execute the analysis script: `python carbon_analysis.py`
4. The script will automatically generate the econometric report (`econometric_results.txt`) and high-resolution volatility plots.

## Artifacts
* **	echnical_report.pdf**: A formally typeset academic paper detailing the mathematical framework and findings.
* **docs/**: Contains the source code for an interactive HTML presentation of the results. This folder is structured to be deployed directly via GitHub Pages.
