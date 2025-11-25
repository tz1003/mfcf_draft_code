"""
data_loader.py - Data Loading Utilities

This module provides functions to load and process test results from JSON files.
These functions are used across all analysis scripts to maintain consistency.

Key Functions:
- list_all_files(): Discover all test result directories and files
- find_target_file(): Load specific result files across multiple test runs
- load_all_results(): High-level function to load complete result sets

Teaching Note:
Understanding how data is organized and loaded is crucial for reproducing
the analysis. The directory structure follows the pattern:
    testing={test_window}/
        sum_up_folder_{train_window}_{test_window}/
            test_folder_{train_window}_1/
                result_file_1.json
                result_file_2.json
                ...
            test_folder_{train_window}_2/
                ...
"""

import os
import json
import numpy as np
from typing import List, Tuple, Dict, Any


def list_all_files(target_dir: str = None) -> Tuple[List[str], List[str]]:
    """
    Discover all test subdirectories and JSON result files.

    This function scans a target directory for subdirectories starting with 'test'
    and collects all JSON files within them. This is the first step in loading
    test results.

    Parameters
    ----------
    target_dir : str, optional
        Directory to search. If None, uses current working directory.

    Returns
    -------
    all_sub_directory : list of str
        Paths to all subdirectories starting with 'test'
    all_result_file_name : list of str
        Unique names of all JSON files found (not full paths)

    Examples
    --------
    >>> sub_dirs, file_names = list_all_files('testing=20/sum_up_folder_150_20/')
    >>> print(f"Found {len(sub_dirs)} test folders")
    >>> print(f"Found {len(file_names)} unique result files")

    Notes
    -----
    - Only searches one level deep (immediate subdirectories)
    - Only includes directories whose names start with 'test'
    - File names are deduplicated (same filename in multiple folders counted once)
    """
    # Use current directory if none specified
    if target_dir is None:
        target_dir = os.getcwd()

    all_result_file_name = []
    all_sub_directory = []

    # Check if target directory exists
    if not os.path.exists(target_dir):
        print(f"Warning: Target directory not found: {target_dir}")
        return [], []

    # Step 1: Find all subdirectories starting with 'test'
    # These are individual test run folders
    for item_name in os.listdir(target_dir):
        item_path = os.path.join(target_dir, item_name)
        if os.path.isdir(item_path) and item_name.startswith('test'):
            all_sub_directory.append(item_path)

    # Step 2: Collect all JSON files from these subdirectories
    # Multiple test runs may have the same file names
    for directory in all_sub_directory:
        try:
            for filename in os.listdir(directory):
                if filename.endswith('.json'):
                    all_result_file_name.append(filename)
        except PermissionError:
            print(f"Warning: Permission denied for directory: {directory}")
            continue

    # Step 3: Return unique file names
    # We deduplicate because the same experiment is run multiple times
    all_result_file_name = list(set(all_result_file_name))

    return all_sub_directory, all_result_file_name


def find_target_file(all_sub_directory: List[str], target_name: str) -> List[Dict[str, Any]]:
    """
    Load a specific JSON file from multiple test subdirectories.

    This function searches for a specific result file across all test runs
    and loads the data from each occurrence. This allows us to aggregate
    results across multiple runs (e.g., 30 independent runs with different seeds).

    Parameters
    ----------
    all_sub_directory : list of str
        List of directory paths to search (from list_all_files)
    target_name : str
        Name of the JSON file to find

    Returns
    -------
    result_list : list of dict
        List of dictionaries, each containing data from one test run.
        Each dict typically has keys: 'return', 'weight'

    Examples
    --------
    >>> sub_dirs, _ = list_all_files('testing=20/sum_up_folder_150_20/')
    >>> filename = 'training=150;clique_size=2;lmda=0;2006 to 2010;method=mean,file=nasdaq.csv_150.json'
    >>> results = find_target_file(sub_dirs, filename)
    >>> print(f"Loaded data from {len(results)} test runs")

    Notes
    -----
    - Silently skips if file not found in a directory (normal behavior)
    - Prints warning if JSON is corrupted
    - Returns empty list if file not found anywhere
    """
    result_list = []

    # Search each test directory for the target file
    for directory in all_sub_directory:
        test_path = os.path.join(directory, target_name)

        try:
            # Try to load JSON data
            with open(test_path, 'r') as file:
                loaded_dict = json.load(file)
                result_list.append(loaded_dict)

        except FileNotFoundError:
            # Normal: File may not exist in all test runs
            # (Some parameter combinations might have failed)
            continue

        except json.JSONDecodeError:
            # Problematic: File exists but is corrupted
            print(f"Warning: Corrupted JSON file: {test_path}")
            continue

        except Exception as e:
            # Catch any other unexpected errors
            print(f"Error reading {test_path}: {str(e)}")
            continue

    return result_list


def load_all_results(data_dir: str, target_filename: str,
                     extract_returns: bool = True,
                     extract_weights: bool = False) -> Dict[str, Any]:
    """
    High-level function to load and aggregate results from multiple test runs.

    This is a convenience function that combines list_all_files and find_target_file,
    and optionally processes the data for common use cases.

    Parameters
    ----------
    data_dir : str
        Path to the data directory (e.g., 'testing=20/sum_up_folder_150_20/')
    target_filename : str
        Name of the result file to load
    extract_returns : bool, default=True
        If True, extract and flatten all return values
    extract_weights : bool, default=False
        If True, extract all weight vectors

    Returns
    -------
    result_dict : dict
        Dictionary containing:
        - 'raw_data': List of raw dictionaries from each test run
        - 'returns': Flattened list of all returns (if extract_returns=True)
        - 'weights': List of all weight arrays (if extract_weights=True)
        - 'num_runs': Number of test runs found

    Examples
    --------
    >>> # Load return data for analysis
    >>> results = load_all_results(
    ...     'testing=20/sum_up_folder_150_20/',
    ...     'training=150;clique_size=2;lmda=0;2006 to 2010;method=mean,file=nasdaq.csv_150.json'
    ... )
    >>> print(f"Loaded {results['num_runs']} test runs")
    >>> print(f"Total return observations: {len(results['returns'])}")
    """
    # Step 1: Discover all test directories
    all_sub_dirs, _ = list_all_files(data_dir)

    # Step 2: Load the target file from all directories
    raw_data = find_target_file(all_sub_dirs, target_filename)

    # Initialize result dictionary
    result_dict = {
        'raw_data': raw_data,
        'num_runs': len(raw_data)
    }

    # Step 3: Extract returns if requested
    if extract_returns:
        all_returns = []
        for run_data in raw_data:
            if 'return' in run_data and isinstance(run_data['return'], list):
                # Filter out NaN and convert to float
                for val in run_data['return']:
                    if isinstance(val, (int, float)) and not np.isnan(val):
                        all_returns.append(float(val))
        result_dict['returns'] = all_returns

    # Step 4: Extract weights if requested
    if extract_weights:
        all_weights = []
        for run_data in raw_data:
            if 'weight' in run_data and isinstance(run_data['weight'], list):
                # Convert to numpy arrays
                for weight_vec in run_data['weight']:
                    if isinstance(weight_vec, list):
                        all_weights.append(np.array(weight_vec))
        result_dict['weights'] = all_weights

    return result_dict


def validate_data_structure(data_dir: str) -> Dict[str, Any]:
    """
    Validate the data directory structure and provide summary statistics.

    This is a diagnostic function useful for understanding what data is available
    and checking for potential issues.

    Parameters
    ----------
    data_dir : str
        Path to the data directory

    Returns
    -------
    validation_report : dict
        Dictionary containing:
        - 'exists': Whether directory exists
        - 'num_test_folders': Number of test folders found
        - 'num_unique_files': Number of unique result files
        - 'test_folders': List of test folder names
        - 'sample_files': Sample of file names (up to 5)

    Examples
    --------
    >>> report = validate_data_structure('testing=20/sum_up_folder_150_20/')
    >>> print(f"Found {report['num_test_folders']} test runs")
    >>> print(f"Sample files: {report['sample_files']}")
    """
    report = {
        'exists': os.path.exists(data_dir),
        'num_test_folders': 0,
        'num_unique_files': 0,
        'test_folders': [],
        'sample_files': []
    }

    if not report['exists']:
        return report

    # Get directory contents
    sub_dirs, file_names = list_all_files(data_dir)

    report['num_test_folders'] = len(sub_dirs)
    report['num_unique_files'] = len(file_names)
    report['test_folders'] = [os.path.basename(d) for d in sub_dirs]
    report['sample_files'] = file_names[:5]  # First 5 files as sample

    return report


# ========================
# Teaching Example
# ========================

if __name__ == "__main__":
    """
    Example usage of data loading utilities.

    This demonstrates the typical workflow for loading test results.
    """
    # Example 1: Validate data structure
    print("=" * 60)
    print("Example 1: Validating data structure")
    print("=" * 60)

    data_dir = "testing=20/sum_up_folder_150_20/"
    report = validate_data_structure(data_dir)

    if report['exists']:
        print(f"✓ Directory exists: {data_dir}")
        print(f"✓ Found {report['num_test_folders']} test folders")
        print(f"✓ Found {report['num_unique_files']} unique result files")
    else:
        print(f"✗ Directory not found: {data_dir}")

    # Example 2: Load specific results
    print("\n" + "=" * 60)
    print("Example 2: Loading specific results")
    print("=" * 60)

    target_file = "training=150;clique_size=2;lmda=0;2006 to 2010;method=mean,file=nasdaq.csv_150.json"
    results = load_all_results(data_dir, target_file, extract_returns=True)

    print(f"✓ Loaded {results['num_runs']} test runs")
    if 'returns' in results:
        print(f"✓ Total return observations: {len(results['returns'])}")
        print(f"✓ Mean return: {np.mean(results['returns']):.6f}")
        print(f"✓ Std return: {np.std(results['returns']):.6f}")
