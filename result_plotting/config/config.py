"""
config.py - Centralized Configuration for Result Analysis

This module contains all configuration parameters used across the analysis pipeline.
Centralizing these values makes it easier to:
1. Modify parameters for different experiments
2. Ensure consistency across all analysis scripts
3. Understand what parameters are being used at a glance

For teaching purposes, students can modify these values to explore different
experimental setups without diving into individual scripts.
"""

# ========================
# Time Period Configuration
# ========================

# Time periods for analysis (start_year, end_year)
# Each period represents a different market regime
PERIODS = [
    [2006, 2010],  # Financial crisis period
    [2010, 2014],  # Recovery period
    [2015, 2019],  # Bull market period
    [2019, 2023]   # COVID and post-COVID period
]

# Human-readable period labels for plots
PERIOD_LABELS = {
    '2006': '2006-2010',
    '2010': '2010-2014',
    '2015': '2015-2019',
    '2019': '2019-2023'
}


# ========================
# Network Structure Configuration
# ========================

# Clique sizes define the network structure complexity
# - 2: Pairwise connections (simplest)
# - 3, 5: Higher-order dependencies
# - 'full': Full network (dense precision matrix)
# - 'equal': Equal weight benchmark (no network)
CLIQUE_SIZES = [2, 3, 5, 'full', 'equal']

# Clique sizes for focused analysis (subset of above)
CLIQUE_SIZES_FOCUSED = [5, 'full']


# ========================
# Time Window Configuration
# ========================

# Training window sizes (in trading days)
# Larger windows = more stable estimates but less adaptive
# Smaller windows = more responsive but noisier
TRAINING_WINDOWS = [150, 200, 300, 500, 800]

# Testing window sizes (in trading days)
# Currently focused on 20-day forward testing
TESTING_WINDOWS = [20]

# Default windows for single-window analysis
DEFAULT_TRAINING_WINDOW = 150
DEFAULT_TESTING_WINDOW = 20


# ========================
# Data Configuration
# ========================

# Default data file
DATA_FILE = 'nasdaq.csv'

# Lambda (leverage) parameter for portfolio optimization
# '0' means minimum variance portfolio (no leverage)
LAMBDA_VALUE = '0'


# ========================
# Plotting Configuration
# ========================

# Color scheme for different clique sizes
CLIQUE_COLORS = {
    2: 'lightblue',
    3: 'lightgreen',
    5: 'lightcoral',
    'full': '#000000',    # Black for full network
    'equal': '#2F4F4F'    # Dark gray for equal weight benchmark
}

# Color scheme for stability analysis (simplified)
STABILITY_COLORS = {
    5: 'blue',
    'full': 'grey',
    'equal': 'green'
}

# Figure size defaults (width, height in inches)
FIGURE_SIZE_SINGLE = (20, 6)   # For single-row plots
FIGURE_SIZE_MULTI = (20, 12)   # For multi-row plots

# Font sizes for plots
FONT_SIZE_TITLE = 20
FONT_SIZE_LABEL = 20
FONT_SIZE_TICK = 10
FONT_SIZE_LEGEND = 20
FONT_SIZE_SUPTITLE = 26


# ========================
# Directory Configuration
# ========================

# Directory structure for test results
# Pattern: testing={test_window}/sum_up_folder_{train_window}_{test_window}/
def get_data_directory(training_window, testing_window):
    """
    Generate the path to the data directory for a given window configuration.

    Parameters
    ----------
    training_window : int
        Training window size
    testing_window : int
        Testing window size

    Returns
    -------
    str
        Path to the data directory
    """
    return f'testing={testing_window}/sum_up_folder_{training_window}_{testing_window}/'


# ========================
# File Naming Configuration
# ========================

def get_result_filename(training_window, clique_size, lambda_val, start_year,
                        end_year, method, data_file):
    """
    Generate standardized filename for result JSON files.

    This ensures consistent file naming across all test runs.

    Parameters
    ----------
    training_window : int
        Training window size
    clique_size : int or str
        Clique size (2, 3, 5, 'full', or 'equal')
    lambda_val : str
        Lambda value for optimization
    start_year : int
        Start year of the period
    end_year : int
        End year of the period
    method : str
        Optimization method ('mean', 'full', 'equal')
    data_file : str
        Name of the data file

    Returns
    -------
    str
        Standardized filename

    Examples
    --------
    >>> get_result_filename(150, 2, '0', 2006, 2010, 'mean', 'nasdaq.csv')
    'training=150;clique_size=2;lmda=0;2006 to 2010;method=mean,file=nasdaq.csv_150.json'
    """
    if clique_size == 'full':
        filename = (f"training={training_window};clique_size=2;lmda={lambda_val};"
                   f"{start_year} to {end_year};method={clique_size},"
                   f"file={data_file}_{training_window}.json")
    elif clique_size == 'equal':
        filename = (f"training={training_window};clique_size=2;lmda={clique_size};"
                   f"{start_year} to {end_year};method={clique_size},"
                   f"file={data_file}_{training_window}.json")
    else:
        filename = (f"training={training_window};clique_size={clique_size};lmda={lambda_val};"
                   f"{start_year} to {end_year};method={method},"
                   f"file={data_file}_{training_window}.json")
    return filename


# ========================
# Analysis Configuration
# ========================

# Metrics to analyze
AVAILABLE_METRICS = ['leverage', 'turnover', 'return', 'std', 'variance']

# Default metric for stability analysis
DEFAULT_STABILITY_METRIC = 'turnover'


# ========================
# Teaching Notes
# ========================

"""
HOW TO USE THIS CONFIGURATION:

1. To run analysis for a different time period:
   - Modify PERIODS list

2. To test different network structures:
   - Modify CLIQUE_SIZES list

3. To experiment with different training windows:
   - Modify TRAINING_WINDOWS list

4. To change color scheme:
   - Modify CLIQUE_COLORS or STABILITY_COLORS dictionaries

5. To analyze different data:
   - Modify DATA_FILE variable

Example workflow:
    from config import config

    # Use centralized configuration
    for period in config.PERIODS:
        start, end = period
        print(f"Analyzing period: {start}-{end}")
"""
