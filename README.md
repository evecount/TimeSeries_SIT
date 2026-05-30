# Comprehensive Time Series & Quantitative Finance Walkthrough: Bitcoin Forecasting

Welcome to your custom, text-based textbook for the **Bitcoin Time Series Forecasting (ICT3505C)** course! This guide is written in clear, structured, and descriptive blocks of text, designed specifically for analytical learners who prefer deep explanations over video lectures.

---

## 1. Core Concepts in Time Series & Asset Exploration

Time-series forecasting on high-volatility financial assets like **Bitcoin (BTC)** requires unique modeling techniques compared to standard static tabular data. 

### **A. Trend, Seasonality, and Cycles**
Financial time series exhibit several overlapping characteristics:
* **Trend**: Long-term upward or downward movement (e.g., Bitcoin's secular upward trend over the decade).
* **Seasonality**: Patterns that repeat at fixed intervals (e.g., weekly trading volumes dipping on weekends).
* **Cycles**: Fluctuations without a fixed period (e.g., Bitcoin's 4-year halving cycles). 
  * *Exploration Verdict*: Closing price analysis shows clear cyclical phases—a peak in late 2021, a severe downturn in 2022, a consolidation phase in 2023, and a new All-Time High (ATH) in late 2024.

---

## 2. Smoothing Techniques: SMA vs. EMA

Before feeding raw data to machine learning models, we often smooth time-series data to remove high-frequency noise.

```mermaid
graph TD
    A[Raw Bitcoin Price] -->|Simple Equal Weighting| B[Simple Moving Average - SMA]
    A -->|Exponential Decay Weighting| C[Exponential Moving Average - EMA]
    B -->|Lower sensitivity to short-term jitter| D[Smoothed Signal]
    C -->|High weight on recent price| E[Fast-reacting Signal]
```

### **A. Simple Moving Average (SMA)**
The SMA represents the arithmetic mean of the closing prices over a specific window of size $N$:
$$\text{SMA}_t = \frac{1}{N} \sum_{i=0}^{N-1} P_{t-i}$$
* **Intuition**: Every day in the window has equal weight ($1/N$). This provides a highly stable, slow-moving trend line that is heavily robust against brief, speculative spikes (short-term noise).

### **B. Exponential Moving Average (EMA)**
The EMA assigns exponentially decaying weights to older observations. The current price has the highest weight:
$$\text{EMA}_t = \alpha \cdot P_t + (1 - \alpha) \cdot \text{EMA}_{t-1}$$
where $\alpha = \frac{2}{N+1}$ is the smoothing factor.
* **Intuition**: Because it reacts quickly to recent price changes, EMA is excellent for trend-following traders, but it can suffer from "whipsawing" (false breakout signals) during periods of high consolidation and noise.
* **Performance Comparison**: In this assignment, **SMA out-performed EMA** in Mean Squared Error (MSE). This is because Bitcoin's extreme short-term volatility acts as noise; the equal weighting of SMA effectively filtered out this noise, whereas the EMA over-indexed on temporary speculative swings.

---

## 3. Advanced Feature Engineering for Finance

Standard models like linear regression assume input variables are stationary. Feeding raw asset prices directly into a model violates this (since prices trend upwards). We solve this via specialized quantitative transformations:

### **A. Logarithmic Returns (Log Returns)**
Instead of simple percentage change, we calculate the log return over a lag period of $d$ days:
$$R_{t, d} = \ln\left(\frac{P_t}{P_{t-d}}\right)$$
* **Why Log Returns?**
  1. **Time Additivity**: If you calculate the log return from Day 1 to Day 2, and Day 2 to Day 3, their sum is exactly the log return from Day 1 to Day 3: $\ln(A/B) + \ln(B/C) = \ln(A/C)$. Simple percentage changes do not possess this property.
  2. **Stationarity**: Log returns fluctuate around a constant mean (usually near zero) and have constant variance, satisfying regression assumptions.

### **B. Winsorization (Quantile Clipping)**
Financial return distributions have "fat tails" (extreme outliers like crash days or massive rally days).
* **The Operation**: We clip features at the 5th percentile ($P_5$) and 95th percentile ($P_{95}$).
* **Intuition**: This preserves the data's general structure while preventing extreme, non-representative historical anomalies from pulling the regression weights off-center.

### **C. Cyclical Time Encoding**
Day of the week (0 to 6) is categorical but cyclical (Sunday connects back to Monday).
* **The Math**: We map the integers 0–6 onto a unit circle using Sine and Cosine functions:
  $$\text{sin\_day} = \sin\left(\frac{2\pi \cdot \text{day}}{7}\right), \quad \text{cos\_day} = \cos\left(\frac{2\pi \cdot \text{day}}{7}\right)$$
* **Intuition**: This enables the linear model to understand that the transition from Sunday (6) to Monday (0) is a smooth, continuous distance of 1 unit rather than a jump of 6 units.

---

## 4. Modeling & Optimization: OLS vs. SGD

To predict future log returns, we build linear models. We can solve for the optimal weights in two ways:

### **A. Ordinary Least Squares (OLS)**
OLS finds the mathematical weights $W$ that minimize the sum of squared residuals using a closed-form matrix equation:
$$W = (X^T X)^{-1} X^T y$$
* **Intuition**: This is the exact, mathematically perfect global minimum of the loss surface. It is calculated in a single analytical operation.

### **B. Stochastic Gradient Descent (SGD)**
SGD is an iterative optimization algorithm. It starts with random weights and updates them step-by-step in the opposite direction of the gradient of the loss surface:
$$W_{new} = W_{old} - \eta \cdot \nabla L(W)$$
where $\eta$ is the learning rate.
* **Why use SGD if OLS is exact?** In huge datasets where the matrix inversion $(X^TX)^{-1}$ is computationally impossible, SGD is extremely fast and scalable.
* **Convergence**: On well-scaled data with a tuned learning rate (e.g., $\eta = 0.005$), SGD successfully converges to the near-identical global minimum of OLS, yielding the exact same test MSE.

---

## 5. Regularization: Lasso (L1) vs. Ridge (L2)

To prevent models from overfitting on many lag features, we add penalty terms to the loss function.

```mermaid
graph TD
    A[Loss Function: MSE] -->|Add L1 Norm Penalty| B[Lasso Regression - L1]
    A -->|Add L2 Norm Penalty| C[Ridge Regression - L2]
    B -->|Drives weights to EXACTLY ZERO| D[Sparse Feature Selection]
    C -->|Proportionally shrinks weights| E[Reduces Collinearity]
```

### **A. Lasso Regression (L1 Penalty)**
Lasso adds the sum of absolute values of the weights to the loss:
$$\text{Loss} = \text{MSE} + \alpha \sum |w_i|$$
* **Key Feature (Sparsity)**: The L1 penalty forces the weights of less important features to become **exactly zero**. Lasso acts as a built-in feature selector.
* **Bitcoin Context**: Since many lag features (e.g., return of 10 days ago vs. 9 days ago) are highly redundant, Lasso successfully zeroed out the useless lags and outperformed Ridge, achieving a lower Test MSE.

### **B. Ridge Regression (L2 Penalty)**
Ridge adds the sum of squared values of the weights to the loss:
$$\text{Loss} = \text{MSE} + \alpha \sum w_i^2$$
* **Key Feature (Shrinkage)**: The L2 penalty shrinks all weights proportionally close to zero, but **never makes them exactly zero**. It keeps all features, which is highly useful when all inputs have weak predictive signals, but suffers when features are highly collinear or redundant.


---

## 📬 Contact & Questions
If you have any questions, insights, or want to collaborate on quantitative finance and time-series forecasting, feel free to reach out:
* **Email**: [2504137@sit.singaporetech.edu.sg](mailto:2504137@sit.singaporetech.edu.sg)

---

## 🏆 Credits & Collaboration
* **Lead Researcher & Developer**: **Gwendalynn Lim Wan Ting** (SIT Student, Honours Applied Computing)
* **AI Collaborative Partner**: **Antigravity** (Google DeepMind Team)

*Let's build, understand, and connect!* 🎓✨
