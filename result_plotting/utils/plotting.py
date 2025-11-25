"""
plotting.py - Shared Plotting Utilities

This module contains common plotting utilities used across different
visualization scripts. These functions handle common tasks like:
- Path construction
- Y-axis limit calculation
- Legend creation
- Layout finalization

Author: Research Team
Date: 2024
"""

import numpy as np


def get_data_path(training_window, testing_window):
    """
    Construct the path to the test results directory.

    The directory structure follows the pattern:
    testing={test_window}/sum_up_folder_{train_window}_{test_window}/

    This standardized path format is used throughout the project to
    organize results by testing and training window combinations.

    Parameters
    ----------
    training_window : int
        Training window size (e.g., 150, 200, 300, 500, 800)
    testing_window : int
        Testing window size (e.g., 1, 20)

    Returns
    -------
    str
        Path to the data directory

    Examples
    --------
    >>> get_data_path(200, 20)
    'testing=20/sum_up_folder_200_20/'
    """
    return f'testing={testing_window}/sum_up_folder_{training_window}_{testing_window}/'


def calculate_y_limits(data_dict):
    """
    Calculate appropriate y-axis limits for boxplot visualizations.

    This function finds the global min/max across all data series and
    adds 5% padding on both sides for better visualization. This ensures
    all plots in a row share the same y-axis scale for fair comparison.

    Algorithm:
    1. Collect all numeric values from all series
    2. Find global min and max
    3. Calculate range and add 5% padding
    4. Return (y_min, y_max) tuple

    Parameters
    ----------
    data_dict : dict
        Nested dictionary containing data arrays
        Structure: {period: {clique_size: [values]}}

    Returns
    -------
    tuple of (float, float)
        (y_min, y_max) - Lower and upper y-axis limits with padding

    Examples
    --------
    >>> data = {'2006-2010': {'2': [0.1, 0.2, 0.3], '3': [0.15, 0.25]}}
    >>> y_min, y_max = calculate_y_limits(data)
    >>> y_min < 0.1 and y_max > 0.3
    True

    Notes
    -----
    The 5% padding ensures that:
    - Extreme values are not cut off
    - Boxplot whiskers have visual breathing room
    - Outlier points are visible
    """
    all_values = []

    # Collect all numeric values from the nested dictionary
    for period_data in data_dict.values():
        for clique_data in period_data.values():
            # Handle both list and array types
            if isinstance(clique_data, (list, np.ndarray)):
                # Filter out NaN and infinite values
                numeric_values = [
                    val for val in clique_data
                    if isinstance(val, (int, float)) and np.isfinite(val)
                ]
                all_values.extend(numeric_values)

    # If no valid data found, return default limits
    if not all_values:
        return (0, 1)

    # Calculate global min and max
    y_min = np.min(all_values)
    y_max = np.max(all_values)

    # Add 5% padding on both sides
    y_range = y_max - y_min

    # Handle edge case where all values are identical
    if y_range == 0:
        padding = abs(y_min) * 0.1 if y_min != 0 else 0.1
    else:
        padding = y_range * 0.05

    return (y_min - padding, y_max + padding)


def filter_numeric_returns(return_list):
    """
    Filter return data to include only valid numeric values.

    Removes NaN, None, infinity, and non-numeric values from a return series.
    This is essential for robust statistical calculations.

    Parameters
    ----------
    return_list : list
        List of return values (may contain mixed types)

    Returns
    -------
    list of float
        Filtered list containing only valid numeric values

    Examples
    --------
    >>> returns = [0.01, None, 0.02, np.nan, 0.03, float('inf')]
    >>> filtered = filter_numeric_returns(returns)
    >>> filtered
    [0.01, 0.02, 0.03]
    """
    if not isinstance(return_list, list):
        return []

    return [
        val for val in return_list
        if isinstance(val, (int, float)) and np.isfinite(val)
    ]


def format_period_label(start_year, end_year):
    """
    Format time period as a readable label.

    Parameters
    ----------
    start_year : int
        Start year of the period
    end_year : int
        End year of the period

    Returns
    -------
    str
        Formatted period label

    Examples
    --------
    >>> format_period_label(2006, 2010)
    '2006-2010'
    """
    return f"{start_year}-{end_year}"


def create_clique_label(clique_size):
    """
    Create human-readable label for clique size.

    Parameters
    ----------
    clique_size : int or str
        Clique size value (2, 3, 5, 'full', 'equal')

    Returns
    -------
    str
        Formatted label

    Examples
    --------
    >>> create_clique_label(5)
    'Clique-5'
    >>> create_clique_label('full')
    'Full Network'
    >>> create_clique_label('equal')
    'Equal Weight'
    """
    if clique_size == 'full':
        return 'Full Network'
    elif clique_size == 'equal':
        return 'Equal Weight'
    else:
        return f'Clique-{clique_size}'


def setup_common_plot_style():
    """
    Apply common matplotlib style settings for consistency.

    This function sets up default parameters used across all plots:
    - Font sizes
    - Line widths
    - Figure DPI
    - Grid style

    Returns
    -------
    dict
        Dictionary of applied settings for reference
    """
    import matplotlib.pyplot as plt

    settings = {
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.dpi': 100,
        'lines.linewidth': 1.5,
        'grid.alpha': 0.3
    }

    plt.rcParams.update(settings)
    return settings


def add_value_labels_to_bars(ax, bars, fmt='{:.3f}'):
    """
    Add value labels on top of bar plots.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes object to add labels to
    bars : matplotlib.container.BarContainer
        Bar container from ax.bar()
    fmt : str, default='{:.3f}'
        Format string for values

    Examples
    --------
    >>> fig, ax = plt.subplots()
    >>> bars = ax.bar([1, 2, 3], [0.5, 0.7, 0.3])
    >>> add_value_labels_to_bars(ax, bars)
    """
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2.,
            height,
            fmt.format(height),
            ha='center',
            va='bottom',
            fontsize=8
        )
