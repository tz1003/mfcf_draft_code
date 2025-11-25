"""
markowirtz_networks.py - Network-based Portfolio Optimization

This module implements portfolio optimization using network structures (MFCF) to estimate
precision matrices. The approach combines Markowitz mean-variance optimization with
sparse network estimation for more robust portfolio construction.

Key Functions:
- generate_cov_mfcf(): Main function for generating covariance and precision matrices
- correlation_from_covariance(): Convert covariance to correlation matrix
"""

import pandas as pd
import numpy as np
import pickle
from MFCF_main import MFCF_Forest
from gain_function import gf_sumsquares_gen
from utils_mfcf import j_LoGo
#from set_up import *
import random
import os
#from TMFG_core import TMFG

# load model
#parent_dir = os.path.abspath(os.path.join(os.getcwd(), '..'))
#model_path = os.path.join(parent_dir, 'rf.sav')
#loaded_model = pickle.load(open(model_path, 'rb'))
#loaded_model = pickle.load(open('dt.sav', 'rb'))

def correlation_from_covariance(covariance):
    """
    Convert a covariance matrix to a correlation matrix.

    Correlation standardizes the covariance by the product of standard deviations,
    making it scale-invariant and bounded between -1 and 1.

    Parameters
    ----------
    covariance : numpy.ndarray
        Covariance matrix (p x p)

    Returns
    -------
    correlation_matrix : numpy.ndarray
        Correlation matrix with values in [-1, 1]
    """
    # Step 1: Calculate standard deviations from diagonal elements
    std_deviations = np.sqrt(np.diag(covariance))

    # Step 2: Replace 0 standard deviations with a small value to avoid division by zero
    # This handles cases where a variable has no variance
    std_deviations[std_deviations == 0] = 1e-6

    # Step 3: Calculate correlation matrix using the formula:
    # Corr(X,Y) = Cov(X,Y) / (std(X) * std(Y))
    correlation_matrix = covariance / np.outer(std_deviations, std_deviations)
    return correlation_matrix

def replace_positive_mean_with_std(df):
    # Step 1: Calculate the mean for each element in the DataFrame
    mean_matrix = df.mean()
    # Step 2: Calculate the standard deviation of the DataFrame
    std_matrix = df.std()
    # Step 2: Replace positive means with the corresponding standard deviation
    #mean_matrix_modified = mean_matrix.copy()  # Create a copy to modify
    for i in range(len(mean_matrix)):
        if mean_matrix[i] > 0:
            mean_matrix[i] = std_matrix[i]  # Replace positive mean with std deviation
        else:
            mean_matrix[i] = -std_matrix[i]  # Replace positive mean with std deviation
    return mean_matrix

# ========================
# Main Function: Portfolio Optimization with Network Structure
# ========================

def generate_cov_mfcf(return_matrix, training_window, ct_control=None,
                      max_clique_size=2, min_clique_size=1,
                      threshold=0, coordiation_number=np.inf, drop_sep=False,
                      method='mean', scaling_factor=1, reg_factor=0.01):
    """
    Generate covariance matrix and precision matrix using MFCF network structure.

    This is the main function that integrates MFCF with Markowitz portfolio optimization.
    It estimates the precision matrix (inverse covariance) using a sparse network structure,
    which is more stable than directly inverting the covariance matrix, especially when
    the number of assets is large relative to the number of observations.

    Parameters
    ----------
    return_matrix : pandas.DataFrame or numpy.ndarray
        Historical return data (n_observations x n_assets)
    training_window : int
        Number of historical observations to use
    ct_control : dict, optional
        Control parameters for MFCF algorithm
    max_clique_size : int, default=2
        Maximum size of cliques in the network (2 = pairwise connections)
    min_clique_size : int, default=1
        Minimum size of initial clique
    threshold : float, default=0
        Minimum gain threshold for adding nodes
    coordiation_number : float, default=np.inf
        Maximum times a separator can be reused
    drop_sep : bool, default=False
        Whether to drop separators after use
    method : str, default='mean'
        Method for estimating expected returns:
        - 'mean': Historical mean
        - 'ema': Exponential moving average
        - 'full': Full covariance (no network structure)
        - 'equal': Equal weights
    scaling_factor : float, default=1
        Factor to annualize returns (e.g., 252 for daily to annual)
    reg_factor : float, default=0.01
        Regularization factor added to diagonal for numerical stability

    Returns
    -------
    sample_mean : pandas.Series
        Estimated expected returns for each asset
    cov : pandas.DataFrame
        Estimated covariance matrix
    adj_matrix : pandas.DataFrame
        Precision matrix (inverse covariance) or adjacency matrix
    """

    # Convert return matrix to DataFrame with standardized column names
    df = pd.DataFrame(np.array(return_matrix),
                     columns=['col_{}'.format(i) for i in range(len(np.array(return_matrix)[0]))])

    # ========================
    # Step 1: Estimate Expected Returns
    # ========================

    if method == 'mean':
        # Historical mean: Simple average of past returns
        sample_mean = df.mean()
        sample_mean = sample_mean * scaling_factor

    elif method == 'ema':
        # Exponential moving average: Gives more weight to recent observations
        # span = len(df)//5 means the decay factor emphasizes recent 20% of data
        sample_mean = df.ewm(span=len(df)//5, adjust=False).mean().iloc[-1]
        sample_mean = sample_mean * scaling_factor

    elif method == 'tmfg':
        sample_mean = df.mean()
        sample_mean = sample_mean*scaling_factor
        cov = df.cov()*scaling_factor
        W = np.array(correlation_from_covariance(cov)**2)
        model = TMFG()
        cliques, seps, adj_matrix = model.fit_transform(W,cov, output='logo')
        adj_matrix = pd.DataFrame(adj_matrix, columns=['col_{}'.format(i) for i in range(len(adj_matrix[0]))])   
        return sample_mean, cov, adj_matrix
    

    elif method == 'full' or 'equal':
        # Full covariance method: Use direct matrix inversion (no network structure)
        # This is the traditional Markowitz approach

        sample_mean = df.mean()
        sample_mean = sample_mean * scaling_factor

        # Calculate sample covariance matrix
        cov_df = df.cov()

        # Add regularization to diagonal for numerical stability
        # Regularization prevents the matrix from being singular and improves conditioning
        # reg_factor * variance ensures the regularization is proportional to asset volatility
        adjusted_cov_df = cov_df + np.diag(reg_factor * df.var().values)
        cov = adjusted_cov_df

        # Compute precision matrix by direct inversion
        # Note: This can be unstable when n_assets >> n_observations
        adj_matrix = np.linalg.inv(cov)
        return sample_mean, cov, adj_matrix
    
    # ========================
    # Step 2: Estimate Covariance Matrix with Regularization
    # ========================

    # Calculate sample covariance matrix
    cov_df = df.cov()

    # Add regularization to diagonal elements for numerical stability
    # This shrinks extreme values toward zero and prevents singular matrices
    adjusted_cov_df = cov_df + np.diag(reg_factor * df.var().values)
    cov = adjusted_cov_df

    # ========================
    # Step 3: Prepare Similarity Matrix for MFCF
    # ========================

    # Convert covariance to correlation, then square it to get similarity weights
    # Squaring emphasizes strong correlations (both positive and negative)
    # W will be used as edge weights in the network construction
    W = np.array(correlation_from_covariance(cov)**2)
    
    # ========================
    # Step 4: Configure MFCF Control Parameters
    # ========================

    # Initialize control parameters if not provided
    if ct_control is None:
        ct_control = {
            'max_clique_size': max_clique_size,  # Maximum clique size (2 = pairwise)
            'min_clique_size': min_clique_size,  # Minimum initial clique size
            'threshold': threshold,               # Minimum gain to add a node
            'coordination_num': coordiation_number,  # Separator reuse limit
            'drop_sep': drop_sep                  # Drop separators after use
        }
    else:
        # Fill in missing parameters with defaults
        if 'max_clique_size' not in ct_control.keys():
            ct_control['max_clique_size'] = max_clique_size
        if 'min_clique_size' not in ct_control.keys():
            ct_control['min_clique_size'] = min_clique_size
        if 'coordination_num' not in ct_control.keys():
            ct_control['coordination_num'] = coordiation_number
        if 'drop_sep' not in ct_control.keys():
            ct_control['drop_sep'] = drop_sep

    # Handle 'full' as a special case (use pairwise connections)
    if ct_control['max_clique_size'] == 'full':
        ct_control['max_clique_size'] = 2

    # ========================
    # Step 5: Construct Network Structure using MFCF
    # ========================

    # Build clique tree from similarity matrix W
    # This identifies groups of assets that are strongly connected
    # Returns:
    #   - cliques: Groups of assets with strong dependencies
    #   - separators: Shared assets between cliques
    #   - peo: Perfect elimination order
    #   - tree: Tree structure connecting cliques
    cliques, separators, peo, tree = MFCF_Forest(W, ct_control, gf_sumsquares_gen)

    # ========================
    # Step 6: Compute Precision Matrix using LoGo Formula
    # ========================

    # The LoGo (Local-to-Global) formula computes the precision matrix from cliques:
    # J = Σ(inverse of clique covariances) - Σ(inverse of separator covariances)
    #
    # Key advantage: Instead of inverting a large p×p matrix, we only invert
    # small clique matrices (much more stable and efficient)
    #
    # Mathematical basis: For a clique tree decomposition,
    # Precision = Σ_cliques Σ_c^{-1} - Σ_separators Σ_s^{-1}
    # where Σ_c and Σ_s are sub-covariance matrices
    J = j_LoGo(np.array(cov), cliques, separators)

    # Convert to DataFrame for easier handling
    adj_matrix = pd.DataFrame(J, columns=['col_{}'.format(i) for i in range(len(J[0]))])

    return sample_mean, cov, adj_matrix

