import pandas as pd
import numpy as np
from markowirtz_networks import generate_cov_mfcf
import pickle
import random
import itertools
from concurrent.futures import ProcessPoolExecutor
import json
import argparse
import subprocess
import os
import shutil
import requests
import sys

def install_requirements():
    """Install necessary packages"""
    packages = ['pandas', 'numpy', 'scipy']
    print("Checking and installing necessary packages...")
    for package in packages:
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', package], 
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"✓ {package} installed")
        except:
            print(f"⚠ {package} installation failed or already exists")

def create_directories(base_dir, number):
    """Create directory structure"""
    sum_up_folder = f"{base_dir}/sum_up_folder_{number}"
    os.makedirs(sum_up_folder, exist_ok=True)
    print(f"Created summary directory: {sum_up_folder}")
    return sum_up_folder

def send_notification():
    """Send completion notification"""
    try:
        requests.get("https://fwalert.com/f55af74b-e4ab-4852-9ade-e979dc111870", timeout=5)
        print("✓ Completion notification sent")
    except:
        print("⚠ Notification sending failed")

def run_batch_tests(iterations=30, output_base_dir=".", number=300):
    """Execute batch tests"""
    print(f"Starting batch tests, iterations: {iterations}")
    
    # Create summary directory
    sum_up_folder = create_directories(output_base_dir, number)
    
    for i in range(1, iterations + 1):
        print(f"\n=== Starting iteration {i}/{iterations} ===")
        
        # Create test folder
        folder_name = f"{output_base_dir}/test_folder_{number}_{i}"
        os.makedirs(folder_name, exist_ok=True)
        print(f"Created test folder: {folder_name}")
        
        # Set random seed
        random.seed(i)
        
        # Execute original test logic
        try:
            # Save current working directory
            original_cwd = os.getcwd()
            
            # Switch to output directory
            os.chdir(folder_name)
            
            # Copy data files to current directory (if not exists)
            data_files = ['nasdaq.csv']
            for data_file in data_files:
                source_file = os.path.join(original_cwd, data_file)
                if not os.path.exists(data_file):
                    if os.path.exists(source_file):
                        shutil.copy2(source_file, data_file)
                        print(f"Copied data file: {data_file}")
                    else:
                        print(f"Error: Cannot find data file {data_file}, please ensure file exists in {original_cwd} directory")
                        raise FileNotFoundError(f"Cannot find data file: {data_file}")
                else:
                    print(f"Data file already exists: {data_file}")
            
            # Execute original parameter combination logic
            clique_sizes = [2, 3, 5]
            start_end_periods = [('2006', '2010'),('2019', '2023'),('2010', '2014'), ('2015', '2019')]
            methods = ['mean','full',]
            lmda_range = [0,]#0.1, 0.01
            training_window = number  # Use number as training_window
            data_file_range = ['nasdaq.csv']#'ssh500.csv',]#'ftse_full.csv'] #'nasdaq.csv','lse200.csv','chinese.csv'

            for data_file in data_file_range:
                for period in start_end_periods:
                    start = period[0]
                    end = period[1]
                    return_rate_matrix = prepare_data(data_file, start=start, end=end)
                    for method in methods:
                        for clique_size in clique_sizes:
                            process_parameters(start, end, method, clique_size, lmda_range, training_window, return_rate_matrix, data_file)
            
            # Restore working directory
            os.chdir(original_cwd)
            
            # Move folder to summary directory
            shutil.move(folder_name, sum_up_folder)
            print(f"✓ Iteration {i} completed, results moved to summary directory")
            
        except Exception as e:
            print(f"✗ Iteration {i} failed: {str(e)}")
            # Restore working directory
            os.chdir(original_cwd)
            continue
    
    print(f"\n=== Batch testing completed ===")
    print(f"All result files located in: {sum_up_folder}")
    
    # Send completion notification
    send_notification()

def remove_no_change_col(df):
    # Assume `data` is your dataset (2D numpy array or pandas DataFrame)
    stddev = np.std(df, axis=0)  # Calculate standard deviation for each column
    # Check which columns have zero or NaN standard deviation
    problematic_columns = np.where(np.isnan(stddev) | (stddev == 0))[0]
    return problematic_columns

# prepare data set
def prepare_data(filename,start = '2006',end='2011',sample_size=150):
    start = '%s-01-01'%start
    end='%s-01-01'%end
    #start = '2006-01-01'
    #end = '2006-01-31'
    df = pd.read_csv(filename)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df[df['Date']>pd.to_datetime(start)]
    df = df[df['Date']<pd.to_datetime(end)]
    df.sort_values(by='Date')
    df.reset_index(inplace=True,drop=True)
    df = df.dropna(axis=1)
    print(filename)
    print('ticker numbers: %d'%len(df.columns))
    #date_list = df['Date'].tolist()
    df.drop(['Date'],axis=1,inplace=True)

    # find return rate
    return_rate_matrix = df / df.shift(1) - 1
    return_rate_matrix = return_rate_matrix.iloc[1:]
    return_rate_matrix.reset_index(inplace=True,drop=True)

    # Count the number of zeros in each column
    zeros_count = (return_rate_matrix == 0).sum()
    # Filter columns where zeros are less than 100
    return_rate_matrix = return_rate_matrix.loc[:, zeros_count < 100]

    if len(return_rate_matrix.columns.tolist())<sample_size:
        print('insufficient tickers!')
    else:
        element = random.sample(return_rate_matrix.columns.tolist(),sample_size)
        return_rate_matrix = return_rate_matrix[element]

    #return_rate_matrix.insert(loc=0,column = 'Date',value = date_list[1:])
    #return_rate_matrix.insert(loc=0,column = 'Index',value = np.arange(len(return_rate_matrix)))
    print(len(return_rate_matrix))
    return return_rate_matrix

# Define the main process function
def process_parameters(start, end, method, clique_size, lmda_range, training_window, return_rate_matrix,data_file = 'nasdaq.csv'):
    
    ct_control = {
        'max_clique_size': clique_size,
        'min_clique_size': 1,
        'threshold': 0.00,
        'coordination_num': np.inf,
        'drop_sep': False,
    }
    #title = f"training={training_window};clique_size={clique_size};lmda={lmda:.3f};{start} to {end};method={method}"
    return_sum = []
    weight_sum = []
    trading_date = 800 - training_window
    testing_window = 20
    # Create a dictionary to store results for each lambda
    results = {lmda: {'return_sum': [], 'weight_sum': []} for lmda in lmda_range}
    results['equal']={'return_sum': [], 'weight_sum': []}

    while trading_date + testing_window < len(return_rate_matrix):
    
        #try:
        next_date = return_rate_matrix.iloc[trading_date + training_window :trading_date + training_window + testing_window]

        if method == 'mean':
            df = return_rate_matrix.iloc[trading_date:trading_date + training_window]
            in_sample_mean, cov, adj_matrix = generate_cov_mfcf(df, training_window, ct_control=ct_control, method=method)
            mean = np.array(in_sample_mean)
            a = np.ones(len(adj_matrix)).T.dot(adj_matrix.dot(np.ones(len(adj_matrix))))
            b = np.ones(len(adj_matrix)).T.dot(adj_matrix.dot(mean))

            for lmda in lmda_range:
                # Compute gamma and optimised weights for the current lambda
                gamma = (1 - lmda * b) / a
                optimised_weight = adj_matrix.dot(mean * lmda + gamma * np.ones(len(mean)))
                normalised_weights = optimised_weight / np.sum(optimised_weight)

                # Calculate return and store the results
                weights = np.array(normalised_weights)
                ret = next_date.mean().dot(weights)

                # Append results to the corresponding lists for the current lambda
                results[lmda]['return_sum'].append(ret)
                results[lmda]['weight_sum'].append(weights)

        elif method == 'full' and clique_size==2:
            df = return_rate_matrix.iloc[trading_date:trading_date + training_window]
            in_sample_mean, cov, adj_matrix = generate_cov_mfcf(df, training_window, ct_control=ct_control, method=method)
            mean = np.array(in_sample_mean)
            a = np.ones(len(adj_matrix)).T.dot(adj_matrix.dot(np.ones(len(adj_matrix))))
            b = np.ones(len(adj_matrix)).T.dot(adj_matrix.dot(mean))

            for lmda in lmda_range:
                # Compute gamma and optimised weights for the current lambda
                gamma = (1 - lmda * b) / a
                optimised_weight = adj_matrix.dot(mean * lmda + gamma * np.ones(len(mean)))
                normalised_weights = optimised_weight / np.sum(optimised_weight)

                # Calculate return and store the results
                weights = np.array(normalised_weights)
                ret = next_date.mean().dot(weights)

                # Append results to the corresponding lists for the current lambda
                results[lmda]['return_sum'].append(ret)
                results[lmda]['weight_sum'].append(weights)

        elif method == 'equal' and clique_size == 2:
            weights = np.array([1/len(next_date.columns)]*len(next_date.columns))
            ret = next_date.mean().dot(weights)
            # Append results to the corresponding lists for the current lambda
            results['equal']['return_sum'].append(ret)
            results['equal']['weight_sum'].append(weights)

        #except:
        #    print('=============error=============',len(df),ct_control['max_clique_size'],start,data_file)
    
        trading_date += 1
        print(trading_date)


    # Save the results for each lambda using pickle
    for lmda, data in results.items():
        if len(data)!=0:
            title = f"training={training_window};clique_size={clique_size};lmda={lmda};{start} to {end};method={method},file={data_file}"
            #with open(f"{title}.pkl", "wb") as f:
            #    pickle.dump(data, f)
            #    print(f"Saved results for lambda={lmda}: {title}")
            
            # Save the data as a .json file in the output directory
            new_dict = {}
            new_dict['return']=data['return_sum']
            new_dict['weight'] = [array.tolist() for array in data['weight_sum']]            
            with open(f"{title}_{training_window}.json", 'w') as json_file:
                json.dump(new_dict, json_file, ensure_ascii=False, indent=4)
                print(f"Saved results for lambda={lmda}: {title}")


def run_single_test():
    """Run single test (original logic)"""
    clique_sizes = [2, 5]
    start_end_periods = [('2006', '2010'),('2019', '2023'),('2010', '2014'), ('2015', '2019')]
    methods = ['mean','full',]
    lmda_range = [0,]#0.1, 0.01
    training_window = 300
    data_file_range = ['nasdaq.csv']#'ssh500.csv',]#'ftse_full.csv'] #'nasdaq.csv','lse200.csv','chinese.csv'

    #return_rate_matrix = prepare_data('nasdaq.csv', start=start_end_periods[0][0], end=start_end_periods[0][1])

    # Create combinations of all parameters
    #param_combinations = itertools.product(data_file_range, start_end_periods, methods, clique_sizes, lmda_range)
    for data_file in data_file_range:
        for period in start_end_periods:
            start = period[0]
            end = period[1]
            return_rate_matrix = prepare_data(data_file, start=start, end=end)
            for method in methods:
                for clique_size in clique_sizes:
                    process_parameters(start, end, method, clique_size, lmda_range, training_window, return_rate_matrix, data_file)

def main():
    """Main function to handle command line arguments and execute corresponding tests"""
    parser = argparse.ArgumentParser(description='MFCF Test Script')
    parser.add_argument('--output-dir', default='.', help='Output directory path')
    parser.add_argument('--iterations', type=int, default=30, help='Number of iterations for batch testing')
    parser.add_argument('--number', type=int, default=300, help='Training window size')
    parser.add_argument('--batch', action='store_true', help='Whether to execute batch testing')
    parser.add_argument('--single', action='store_true', help='Whether to execute single test')
    
    args = parser.parse_args()
    
    # Install dependency packages
    install_requirements()
    
    if args.batch:
        # Execute batch testing
        run_batch_tests(args.iterations, args.output_dir, args.number)
    elif args.single:
        # Execute single test
        print("Starting single test...")
        run_single_test()
        print("Single test completed")
    else:
        # Default execute single test
        print("Starting single test (default mode)...")
        run_single_test()
        print("Single test completed")

if __name__ == "__main__":
    main()

def run_test(batch_mode=False, output_dir=".", iterations=30, number=300, single_mode=False):
    """
    Test function to run directly in Jupyter notebook
    
    Parameters:
    - batch_mode (bool): Whether to execute batch testing, default False
    - output_dir (str): Output directory path, default current directory
    - iterations (int): Number of iterations for batch testing, default 30
    - number (int): Training window size, default 300
    - single_mode (bool): Whether to execute single test, default False
    
    Usage examples:
    # Single test
    run_test()
    
    # Batch testing
    run_test(batch_mode=True)
    
    # Custom parameter batch testing
    run_test(batch_mode=True, output_dir="./results", iterations=50, number=200)
    """
    # Install dependency packages
    install_requirements()
    
    if batch_mode:
        # Execute batch testing
        print(f"Starting batch testing, parameters: output_dir={output_dir}, iterations={iterations}, training_window={number}")
        run_batch_tests(iterations, output_dir, number)
    elif single_mode:
        # Execute single test
        print("Starting single test...")
        run_single_test()
        print("Single test completed")
    else:
        # Default execute single test
        print("Starting single test (default mode)...")
        run_single_test()
        print("Single test completed")

# Simplified Jupyter notebook functions
def quick_test(iterations=5, output_dir="./results"):
    """
    Quick test function - suitable for quick runs in Jupyter notebook
    
    Parameters:
    - iterations (int): Number of iterations, default 5 (quick test)
    - output_dir (str): Output directory, default ./results
    
    Usage examples:
    quick_test()  # Quick test 5 times
    quick_test(10)  # Test 10 times
    quick_test(20, "./my_results")  # Test 20 times, output to my_results directory
    """
    print(f"🚀 Starting quick test ({iterations} iterations)")
    run_test(batch_mode=True, output_dir=output_dir, iterations=iterations, number=300)
    print("✅ Quick test completed!")

def full_test(iterations=30, output_dir="./full_results"):
    """
    Full test function - suitable for formal testing
    
    Parameters:
    - iterations (int): Number of iterations, default 30
    - output_dir (str): Output directory, default ./full_results
    
    Usage examples:
    full_test()  # Full test 30 times
    full_test(50)  # Full test 50 times
    """
    print(f"🔬 Starting full test ({iterations} iterations)")
    run_test(batch_mode=True, output_dir=output_dir, iterations=iterations, number=300)
    print("✅ Full test completed!")