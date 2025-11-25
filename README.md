# Portfolio Optimization with Network-Based Covariance Estimation

This repository contains a comprehensive framework for portfolio optimization using the Maximum Forest of Clique Factorization (MFCF) algorithm, comparing network-based sparse covariance estimation against traditional Markowitz portfolio optimization.

## 📊 Project Overview

This project analyzes portfolio optimization performance across different network structures, time periods (2006-2023), and training/testing configurations using NASDAQ stock data. The key innovation is using sparse network structures to estimate precision matrices more robustly than traditional full covariance matrix inversion.

### Key Concepts

- **MFCF Algorithm**: Maximum Forest of Clique Factorization for sparse precision matrix estimation
- **Network Structures**: Clique-based portfolio construction with varying connectivity levels (2, 3, 5 nodes vs full network)
- **LoGo Formula**: Local-to-Global computation for efficient precision matrix calculation from clique structures
- **Comparative Analysis**: Performance comparison across market regimes and parameter configurations

## 🗂️ Repository Structure

```
result analysis/
├── core_code/                          # Core MFCF implementation
│   ├── MFCF_main.py                    # Main MFCF algorithm implementation
│   ├── markowirtz_networks.py          # Network-based portfolio optimization
│   ├── gain_function.py                # Gain functions for clique construction
│   ├── utils_mfcf.py                   # MFCF utility functions
│   ├── run_test.py                     # Test execution and batch processing
│   └── nasdaq.csv                      # NASDAQ stock price data
├── result_plotting/                    # Analysis and visualization suite
│   ├── config/
│   │   └── config.py                   # Centralized configuration
│   ├── utils/
│   │   ├── __init__.py                 # Utils package initialization
│   │   ├── data_loader.py              # Data loading utilities
│   │   ├── plot_helpers.py             # Plotting utilities
│   │   ├── metrics.py                  # Performance metrics
│   │   └── plotting.py                 # Core plotting functions
│   ├── plotting_function/
│   │   ├── __init__.py                 # Plotting package initialization
│   │   ├── Fig2 Boxplots for the returns.py          # Return distribution analysis
│   │   ├── Fig3 Scatter of turnover and leverage.py  # Risk-return scatter plots
│   │   ├── Fig4 Boxplot of Standard Deviation.py     # Risk distribution analysis
│   │   ├── Fig5 Weight Distribution.py               # Portfolio weight analysis
│   │   ├── Fig6 Lineplot for Turnover and leverage.py # Stability analysis
│   │   ├── box_plot_for_variance.py                  # Variance comparison
│   │   └── network plotting/
│   │       ├── network_plotting_complete.py          # Complete network plotting script
│   │       └── mfcf_sector_comparison.pdf            # Sector analysis results
│   ├── nasdaq.csv                      # NASDAQ stock price data (duplicate)
│   └── CLAUDE.md                       # AI assistant context
└── README.md                           # This file
```

## 🚀 Quick Start

### Prerequisites

```bash
pip install numpy pandas matplotlib scipy
```

### Running the Core Analysis

1. **Generate portfolio test results:**
```bash
cd core_code/
python3 run_test.py --single                    # Single test run
python3 run_test.py --batch --iterations 30     # Batch testing (30 runs)
```

2. **Analyze and visualize results:**
```bash
cd result_plotting/plotting_function/
python3 "Fig2 Boxplots for the returns.py"      # Return analysis
python3 "Fig6 Lineplot for Turnover and leverage.py"  # Stability analysis
python3 "Fig4 Boxplot of Standard Deviation.py" # Risk analysis
```

3. **Generate network visualizations:**
```bash
cd result_plotting/plotting_function/network\ plotting/
python3 network_plotting_complete.py            # Complete network analysis
```

### Example Usage in Python

```python
from core_code.markowirtz_networks import generate_cov_mfcf
import pandas as pd
import numpy as np

# Load data
data = pd.read_csv('core_code/nasdaq.csv')
returns = data.pct_change().dropna()

# Configure MFCF parameters
ct_control = {
    'max_clique_size': 3,      # Network structure complexity
    'min_clique_size': 1,      # Initial clique size
    'threshold': 0.0,          # Minimum gain threshold
    'coordination_num': np.inf, # Separator reuse limit
    'drop_sep': False          # Keep separators
}

# Generate portfolio using MFCF
mean_returns, cov_matrix, precision_matrix = generate_cov_mfcf(
    return_matrix=returns.iloc[:252],  # 1 year of data
    training_window=252,
    ct_control=ct_control,
    method='mean',
    scaling_factor=252  # Annualize
)

print(f"Expected returns shape: {mean_returns.shape}")
print(f"Precision matrix shape: {precision_matrix.shape}")
```

## 📈 Key Algorithms

### 1. MFCF Algorithm (MFCF_main.py)

The core algorithm constructs a forest of clique trees to decompose the precision matrix:

```python
def MFCF_Forest(X, ct_control, gain_function):
    """
    Construct Maximum Forest of Clique Trees from similarity matrix.
    
    Returns:
    - cliques: Groups of strongly connected assets
    - separators: Shared assets between cliques  
    - peo: Perfect elimination order
    - tree: Clique tree structure
    """
```

**Key Advantages:**
- Handles high-dimensional data (many assets, few observations)
- More stable than direct matrix inversion
- Computationally efficient for large portfolios
- Naturally incorporates sparsity structure

### 2. LoGo Formula (utils_mfcf.py)

Computes precision matrix from clique decomposition:

```
Precision Matrix = Σ(clique_precisions) - Σ(separator_precisions)
```

This avoids inverting large matrices by only inverting small clique sub-matrices.

### 3. Network-Based Portfolio Optimization (markowirtz_networks.py)

Integrates MFCF with Markowitz optimization:

1. **Estimate expected returns** (historical mean, EMA, or other methods)
2. **Compute sample covariance** with regularization
3. **Build similarity matrix** from squared correlations
4. **Construct clique tree** using MFCF
5. **Calculate precision matrix** using LoGo formula
6. **Optimize portfolio** using standard Markowitz formulation

## 📊 Analysis Framework

### Network Structures Compared

| Structure | Description | Advantages | Use Cases |
|-----------|-------------|------------|-----------|
| Clique Size 2 | Pairwise connections only | Fastest, most stable | High-dimensional data |
| Clique Size 3 | Small group dependencies | Balance of complexity/stability | Medium-sized portfolios |
| Clique Size 5 | Moderate group structure | Captures local dependencies | Sector-based analysis |
| Full Network | Traditional Markowitz | Captures all dependencies | Small portfolios, rich data |
| Equal Weight | 1/N benchmark | No estimation error | Baseline comparison |

### Time Periods Analyzed

- **2006-2010**: Financial crisis period
- **2010-2014**: Post-crisis recovery  
- **2015-2019**: Bull market expansion
- **2019-2023**: COVID and post-COVID volatility

### Performance Metrics

- **Returns**: Portfolio performance over testing periods
- **Standard Deviation**: Risk/volatility measurement
- **Leverage**: Position concentration (Σ|wi|)
- **Turnover**: Trading frequency (avg Σ|wi,t+1 - wi,t|)
- **Sharpe Ratio**: Risk-adjusted performance

## 🎯 Key Research Questions

1. **Stability**: Do sparse network structures produce more stable portfolio weights?
2. **Performance**: How do returns compare across network complexities?
3. **Risk**: Does network-based estimation improve risk control?
4. **Market Regimes**: How does performance vary across different market conditions?
5. **Dimensionality**: How does the approach scale with portfolio size?

## 📁 Data Structure

### Input Data Format
- **nasdaq.csv**: Stock price data with Date column + stock prices
- Automatically converted to return matrices for analysis

### Output Data Format
Test results stored as JSON files with naming convention:
```
training={window};clique_size={size};lmda={lambda};{start_year} to {end_year};method={method},file=nasdaq.csv_{window}.json
```

Each JSON contains:
```json
{
    "return": [0.001, 0.002, -0.001, ...],  // Daily portfolio returns
    "weight": [                              // Portfolio weights over time
        [0.05, 0.03, 0.02, ...],            // Weights at t=1
        [0.06, 0.03, 0.01, ...]             // Weights at t=2
    ]
}
```

### Directory Structure for Results
```
testing={test_window}/
└── sum_up_folder_{train_window}_{test_window}/
    ├── test_folder_{train_window}_1/
    │   ├── result_file_1.json
    │   └── result_file_2.json
    └── test_folder_{train_window}_2/
```

## 🔧 Configuration

### Core Parameters (run_test.py)

```python
# Network structures to test
clique_sizes = [2, 3, 5]

# Time periods  
start_end_periods = [('2006', '2010'), ('2010', '2014'), 
                     ('2015', '2019'), ('2019', '2023')]

# Optimization methods
methods = ['mean', 'full']

# Regularization parameter
lmda_range = [0]  # 0 = minimum variance

# Training/testing windows
training_window = 300  # Days for model training
testing_window = 20    # Days for forward testing
```

### Visualization Parameters (config/config.py)

```python
# Analysis periods
PERIODS = [
    [2006, 2010],  # Financial crisis
    [2010, 2014],  # Recovery
    [2015, 2019],  # Bull market  
    [2019, 2023]   # COVID era
]

# Network structures
CLIQUE_SIZES = [2, 3, 5, 'full', 'equal']

# Training windows
TRAINING_WINDOWS = [150, 200, 300, 500, 800]

# Color scheme
CLIQUE_COLORS = {
    2: 'lightblue',
    3: 'lightgreen', 
    5: 'lightcoral',
    'full': '#000000',
    'equal': '#2F4F4F'
}
```

## 📚 Mathematical Background

### MFCF Algorithm

The MFCF algorithm solves the problem of sparse precision matrix estimation by decomposing it into cliques:

1. **Similarity Matrix**: W = Correlation(X)²
2. **Clique Construction**: Greedy algorithm maximizing gain function
3. **Tree Structure**: Connect cliques with separators
4. **Precision Estimation**: J = Σ Σc⁻¹ - Σ Σs⁻¹

### Portfolio Optimization

Given precision matrix J and expected returns μ:

**Minimum Variance**: w = J1 / (1ᵀJ1)
**Mean-Variance**: w = J(λμ + γ1) where γ = (1-λ1ᵀJμ)/(1ᵀJ1)

### Gain Function

The gain function guides clique construction by measuring the benefit of adding nodes:
- Prioritizes strong correlations
- Balances clique size vs. connectivity
- Ensures tree structure validity

## 🔬 Research Applications

### Academic Research
- Portfolio optimization methodology
- Network analysis in finance
- High-dimensional covariance estimation
- Sparse matrix methods

### Practical Applications  
- Asset management
- Risk management
- Algorithmic trading
- Fund construction

### Extensions
- Multi-asset class portfolios
- Factor models integration
- Dynamic network structures
- Transaction cost optimization

## 🤝 Contributing

### Code Organization
- **Core algorithms**: Implement in `core_code/`
- **Analysis scripts**: Add to `result_plotting/plotting_function/`
- **Utilities**: Place in appropriate `utils/` directories
- **Documentation**: Update this README and relevant docstrings

### Testing Protocol
1. Run single test to verify functionality
2. Execute batch testing for statistical robustness
3. Generate visualizations to validate results
4. Compare against baseline methods

### Best Practices
- Follow existing code structure and commenting style
- Include comprehensive docstrings
- Add teaching notes for educational use
- Test with multiple parameter configurations

## 📖 References

### Key Papers
- Uhlig, Attefuah, Luo, & Jain: "Maximum Forest of Clique Factorization" 
- Markowitz, H.: "Portfolio Selection" (1952)
- Network-based covariance estimation literature

### Mathematical Foundations
- Graphical models and clique trees
- Sparse precision matrix estimation
- Portfolio optimization theory
- Network analysis methods

## 📄 License & Citation

This code is for educational and research purposes. When using this code, please cite:

```
Network-Based Portfolio Optimization using MFCF Algorithm
[Institution/Author]
[Year]
```

## 💡 Tips for Users

### Getting Started
1. Start with single test runs to understand the workflow
2. Examine the JSON output structure
3. Run visualization scripts to see results
4. Experiment with different clique sizes

### Performance Optimization  
- Use batch mode for statistical analysis
- Adjust training windows based on data availability
- Consider computational constraints for large portfolios
- Monitor memory usage with high-dimensional data

### Troubleshooting
- Verify data file paths and formats
- Check JSON file integrity after batch runs
- Ensure sufficient observations for chosen clique sizes
- Review parameter compatibility across scripts

## 🎯 Summary

This repository provides a complete framework for:
- ✅ Implementing state-of-the-art network-based portfolio optimization
- ✅ Comparing performance across market regimes and network structures  
- ✅ Generating comprehensive visualizations and analysis
- ✅ Supporting both research and educational applications
- ✅ Scaling to high-dimensional portfolio problems

The combination of robust algorithms, comprehensive analysis tools, and clear documentation makes this an ideal platform for advancing portfolio optimization research and education.

---

**Last Updated**: November 2024  
**Status**: Production-ready for research and educational use
**Python Version**: 3.7+