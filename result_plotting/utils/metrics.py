"""
metrics.py - Shared Portfolio Metric Calculations

This module contains all metric calculation functions used across different
visualization scripts. Consolidating these functions reduces code duplication
and ensures consistent calculations.

Available Metrics:
------------------
1. calculate_leverage() - Portfolio leverage (sum of absolute weights)
2. calculate_turnover() - Portfolio turnover (weight changes)
3. calculate_std_from_returns() - Standard deviation of returns
4. calculate_weight_variance() - Variance in portfolio weights

Author: Research Team
Date: 2024
"""

import numpy as np


def calculate_leverage(weight_data):
    """
    Calculate portfolio leverage from weight vectors.

    Leverage is the sum of absolute weights, measuring how concentrated
    the portfolio is. Higher leverage indicates more aggressive positions.

    Mathematical Definition:
    L = Σ|w_i| where w_i are portfolio weights

    Properties:
    - Minimum value: 1 (equal weights with no short selling)
    - Higher values indicate more concentrated/leveraged positions
    - Values > 1 indicate long-short strategies or concentrated bets

    Parameters
    ----------
    weight_data : list of dict
        List of result dictionaries, each containing 'weight' key with
        weight matrix (time x assets)

    Returns
    -------
    float
        Average leverage across all periods and runs

    Examples
    --------
    >>> weight_data = [{'weight': [[0.5, 0.5], [0.6, 0.4]]}]
    >>> calculate_leverage(weight_data)
    1.0
    """
    leverage_values = []

    for run_data in weight_data:
        if 'weight' not in run_data:
            continue

        weight_matrix = np.array(run_data['weight'])

        # Calculate average leverage for this run
        # Leverage at time t = Σ|w_i,t|
        run_leverage = 0
        for t in range(len(weight_matrix)):
            run_leverage += np.abs(weight_matrix[t]).sum()

        # Average over time periods
        avg_leverage = run_leverage / len(weight_matrix)
        leverage_values.append(avg_leverage)

    # Return mean across all runs
    return np.mean(leverage_values) if leverage_values else np.nan


def calculate_turnover(weight_data):
    """
    Calculate portfolio turnover from weight vectors.

    Turnover measures the average change in portfolio weights between
    consecutive periods. Higher turnover indicates more frequent rebalancing,
    which implies higher transaction costs.

    Mathematical Definition:
    T = (1/T) * Σ_t Σ_i |w_i,t - w_i,t-1|

    Properties:
    - Minimum value: 0 (no rebalancing)
    - Higher values indicate more portfolio changes
    - Practical constraint: high turnover = high transaction costs

    Parameters
    ----------
    weight_data : list of dict
        List of result dictionaries, each containing 'weight' key with
        weight matrix (time x assets)

    Returns
    -------
    float
        Average turnover across all periods and runs

    Examples
    --------
    >>> weight_data = [{'weight': [[0.5, 0.5], [0.5, 0.5]]}]
    >>> calculate_turnover(weight_data)
    0.0
    """
    turnover_values = []

    for run_data in weight_data:
        if 'weight' not in run_data:
            continue

        weight_matrix = np.array(run_data['weight'])

        # Calculate turnover for this run
        # Turnover at time t = Σ|w_i,t - w_i,t-1|
        run_turnover = 0
        for t in range(1, len(weight_matrix)):
            weight_change = np.abs(weight_matrix[t] - weight_matrix[t-1]).sum()
            run_turnover += weight_change

        # Average over time periods (excluding first period)
        if len(weight_matrix) > 1:
            avg_turnover = run_turnover / (len(weight_matrix) - 1)
            turnover_values.append(avg_turnover)

    # Return mean across all runs
    return np.mean(turnover_values) if turnover_values else np.nan


def calculate_std_from_returns(return_data, max_length=205):
    """
    Calculate standard deviation of returns for each test run.

    This function computes the standard deviation of the return series
    from each independent test run, giving us a distribution of risk
    estimates across multiple random seeds.

    Parameters
    ----------
    return_data : list of dict
        List of result dictionaries, each containing 'return' key with
        array of portfolio returns
    max_length : int, default=205
        Maximum number of return observations to use (prevents bias from
        different series lengths)

    Returns
    -------
    list of float
        List of standard deviations, one per test run

    Examples
    --------
    >>> return_data = [{'return': [0.01, -0.02, 0.03, -0.01]}]
    >>> std_values = calculate_std_from_returns(return_data)
    >>> len(std_values)
    1
    """
    std_values = []

    for result_dict in return_data:
        # Check if 'return' key exists and has sufficient data
        if ('return' in result_dict and
            isinstance(result_dict['return'], list) and
            len(result_dict['return']) > 1):

            # Filter to numeric values only
            numeric_returns = [
                val for val in result_dict['return']
                if isinstance(val, (int, float))
            ]

            # Truncate to max_length for fair comparison
            numeric_returns = numeric_returns[:max_length]

            # Calculate std if we have enough data
            if len(numeric_returns) > 1:
                std_values.append(np.std(numeric_returns))

    return std_values


def calculate_weight_variance(weight_data):
    """
    Calculate variance of portfolio weights over time.

    This function computes how much each asset's weight varies over time,
    then averages across all assets. Higher variance indicates less stable
    portfolio allocations.

    Weight Variance Interpretation:
    - Low variance: Stable, consistent allocations
    - High variance: Frequently changing allocations
    - Zero variance: Fixed weights (e.g., equal weight portfolio)

    Parameters
    ----------
    weight_data : list of dict
        List of result dictionaries, each containing 'weight' key with
        weight matrix (time x assets)

    Returns
    -------
    list of float
        List of average weight variances, one per test run

    Examples
    --------
    >>> weight_data = [{'weight': [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]}]
    >>> variances = calculate_weight_variance(weight_data)
    >>> variances[0]
    0.0
    """
    variance_values = []

    for result_dict in weight_data:
        if 'weight' not in result_dict:
            continue

        weight_matrix = np.array(result_dict['weight'])

        # Calculate variance for each asset across time
        # weight_matrix shape: (time, assets)
        # Variance computed along time axis (axis=0)
        weight_variances = np.var(weight_matrix, axis=0)

        # Average variance across all assets
        avg_variance = np.mean(weight_variances)
        variance_values.append(avg_variance)

    return variance_values
