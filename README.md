# Portfolio Optimization with MFCF Algorithm

Portfolio optimization analysis using Maximum Forest of Clique Factorization (MFCF) algorithm comparing network-based sparse covariance estimation against traditional methods.

## Project Structure

```
result analysis/
├── core_code/                          # Core MFCF implementation
│   ├── MFCF_main.py                    # Main MFCF algorithm implementation
│   ├── markowirtz_networks.py          # Network-based portfolio optimization
│   ├── gain_function.py                # Gain functions for clique construction
│   ├── utils_mfcf.py                   # MFCF utility functions
│   ├── run_test.py                     # Test execution and batch processing
│   └── nasdaq.csv                      # NASDAQ stock price data
├── result_plotting/                    # Analysis and visualization
│   ├── config/
│   │   └── config.py                   # Configuration parameters
│   ├── utils/
│   │   ├── data_loader.py              # Data loading utilities
│   │   ├── plot_helpers.py             # Plotting utilities
│   │   ├── metrics.py                  # Performance metrics
│   │   └── plotting.py                 # Core plotting functions
│   ├── plotting_function/
│   │   ├── Fig2 Boxplots for the returns.py          # Return distribution analysis
│   │   ├── Fig3 Scatter of turnover and leverage.py  # Risk-return scatter plots
│   │   ├── Fig4 Boxplot of Standard Deviation.py     # Risk distribution analysis
│   │   ├── Fig5 Weight Distribution.py               # Portfolio weight analysis
│   │   ├── Fig6 Lineplot for Turnover and leverage.py # Stability analysis
│   │   ├── box_plot_for_variance.py                  # Variance comparison
│   │   └── network plotting/
│   │       ├── network_plotting_complete.py          # Complete network plotting script
│   │       └── mfcf_sector_comparison.pdf            # Sector analysis results
│   ├── nasdaq.csv                      # NASDAQ stock price data
│   └── CLAUDE.md                       # AI assistant context
└── README.md                           # This file
```

## Code Purpose

### Core Implementation (`core_code/`)
- **MFCF_main.py**: Implements the Maximum Forest of Clique Factorization algorithm
- **markowirtz_networks.py**: Portfolio optimization using network-based covariance estimation
- **gain_function.py**: Gain functions for building clique structures
- **utils_mfcf.py**: Utility functions for MFCF operations
- **run_test.py**: Runs portfolio optimization tests across different parameters

### Analysis & Visualization (`result_plotting/`)
- **Fig2-6 scripts**: Generate specific figures comparing portfolio performance
- **box_plot_for_variance.py**: Variance analysis across methods
- **network_plotting_complete.py**: Comprehensive network visualization tool

### Data
- **nasdaq.csv**: Historical NASDAQ stock price data for analysis

## Usage

1. Run tests: `python3 core_code/run_test.py`
2. Generate plots: Run individual scripts in `result_plotting/plotting_function/`
3. Network analysis: `python3 result_plotting/plotting_function/network\ plotting/network_plotting_complete.py`

## Key Concepts

- **Clique Sizes**: Network connectivity levels (2, 3, 5 nodes vs full network)
- **Training Windows**: Historical data periods (150-800 days)
- **Time Periods**: Market regimes (2006-2010, 2010-2014, 2015-2019, 2019-2023)
- **Methods**: Portfolio construction approaches ('mean', 'full', 'equal')