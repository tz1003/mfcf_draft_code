"""
plots package - Visualization scripts for portfolio analysis results

This package contains all plotting scripts, organized by visualization type.
Each script is self-contained and can be run independently.

Available Scripts:
------------------
1. boxplot_returns.py
   - Boxplots comparing returns across clique sizes and time periods
   - Shows distribution of portfolio returns

2. lineplot_stability.py
   - Line plots showing leverage/turnover vs. training window size
   - Analyzes portfolio stability metrics

3. boxplot_std.py
   - Boxplots of standard deviation distributions
   - Analyzes risk estimation consistency

Usage:
------
All scripts can be run directly:
    python boxplot_returns.py
    python lineplot_stability.py
    python boxplot_std.py

Or imported as modules for custom analysis:
    from plots import boxplot_returns
    boxplot_returns.main()

Configuration:
--------------
Modify config/config.py to change:
- Time periods
- Clique sizes
- Training/testing windows
- Colors and styling

Teaching Focus:
---------------
Each script includes:
- Comprehensive comments explaining every step
- Teaching notes at the bottom
- Clear function documentation
- Examples of best practices
"""

__all__ = [
    'boxplot_returns',
    'lineplot_stability',
    'boxplot_std'
]
