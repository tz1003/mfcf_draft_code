import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import centralized configuration and utilities
from config import config
from utils.data_loader import list_all_files, find_target_file
from utils.metrics import calculate_leverage, calculate_turnover


# ========================
# Configuration
# ========================

# Analysis type: 'leverage' or 'turnover'
ANALYSIS_TYPE = 'turnover'  # Change this to switch between metrics

# Use centralized configuration
PERIODS = config.PERIODS
CLIQUE_SIZES_FOCUSED = config.CLIQUE_SIZES_FOCUSED  # [5, 'full'] for comparison
TRAINING_WINDOWS = config.TRAINING_WINDOWS
TESTING_WINDOWS = config.TESTING_WINDOWS
DATA_FILE = config.DATA_FILE
LAMBDA_VALUE = config.LAMBDA_VALUE
STABILITY_COLORS = config.STABILITY_COLORS


# ========================
# Step 1: Data Loading and Processing
# ========================

def load_stability_data(testing_window, training_windows, periods,
                       clique_sizes, metric_type='turnover'):
    """
    Load and calculate stability metrics for all configurations.

    This function orchestrates:
    1. Loading weight data for all combinations
    2. Calculating the chosen metric
    3. Organizing results for visualization

    Parameters
    ----------
    testing_window : int
        Testing window size
    training_windows : list of int
        Training window sizes to analyze
    periods : list of [int, int]
        Time periods to analyze
    clique_sizes : list
        Clique sizes to compare
    metric_type : str, default='turnover'
        'turnover' or 'leverage'

    Returns
    -------
    plot_data : dict
        Nested dict: plot_data[test_w][period_idx][train_w][clique_key] = metric_value
    """
    # Select calculation function
    if metric_type == 'leverage':
        calculate_metric = calculate_leverage
    else:
        calculate_metric = calculate_turnover

    # Initialize data structure
    plot_data = {
        test_w: {
            p_idx: {
                train_w: {
                    'clique_5': None,
                    'clique_full': None
                } for train_w in training_windows
            } for p_idx in range(len(periods))
        } for test_w in [testing_window]
    }

    print(f"\nLoading {metric_type} data...")
    print(f"Testing window: {testing_window}")
    print(f"Training windows: {training_windows}")

    # Load data for each configuration
    for training_window in training_windows:
        print(f"\n  Training window = {training_window}")

        # Construct data directory path
        folder_path = f'testing={testing_window}/sum_up_folder_{training_window}_{testing_window}/'

        # Discover test directories
        all_sub_directory, _ = list_all_files(folder_path)

        if not all_sub_directory:
            print(f"    Warning: No test directories found in {folder_path}")
            continue

        print(f"    Found {len(all_sub_directory)} test runs")

        # Load data for each period
        for p_idx, (start_year, end_year) in enumerate(periods):
            start_str = str(start_year)
            end_str = str(end_year)

            print(f"    Period {start_year}-{end_year}:")

            # Load data for each clique size
            for clique_size in clique_sizes:
                # Determine clique key for storage
                clique_key = 'clique_5' if clique_size == 5 else 'clique_full'

                # Build filename
                target_filename = config.get_result_filename(
                    training_window, clique_size, LAMBDA_VALUE,
                    start_year, end_year,
                    'mean' if clique_size != 'full' else 'full',
                    DATA_FILE
                )

                # Load weight data from all test runs
                result_list = find_target_file(all_sub_directory, target_filename)

                if result_list:
                    # Calculate metric
                    metric_value = calculate_metric(result_list)
                    plot_data[testing_window][p_idx][training_window][clique_key] = metric_value

                    print(f"      {clique_size}: {metric_value:.4f} "
                          f"(from {len(result_list)} runs)")
                else:
                    print(f"      {clique_size}: No data found")

    return plot_data


# ========================
# Step 2: Visualization
# ========================

def create_stability_lineplot(plot_data, testing_window, training_windows,
                              periods, metric_type='turnover'):
    """
    Create line plot visualization of stability metrics.

    This creates one subplot per time period, showing how the metric
    changes with training window size for different network structures.

    Parameters
    ----------
    plot_data : dict
        Data dictionary from load_stability_data()
    testing_window : int
        Testing window size
    training_windows : list of int
        Training window sizes
    periods : list
        Time periods
    metric_type : str
        'turnover' or 'leverage'

    Returns
    -------
    fig, axes : matplotlib objects
        Figure and axes
    """
    num_periods = len(periods)

    # Create figure with subplots
    fig, axes = plt.subplots(1, num_periods, figsize=(num_periods * 6, 6), sharey=True)

    # Ensure axes is always iterable
    if num_periods == 1:
        axes = np.array([axes])
    else:
        axes = np.array(axes)

    # Calculate global y-limits for consistent scaling
    all_values = []
    for p_idx in range(num_periods):
        for train_w in training_windows:
            for clique_key in ['clique_5', 'clique_full']:
                value = plot_data[testing_window][p_idx][train_w][clique_key]
                if value is not None and not np.isnan(value):
                    all_values.append(value)

    if all_values:
        data_min = min(all_values)
        data_max = max(all_values)
        data_range = data_max - data_min
        y_min_global = data_min - data_range * 0.05
        y_max_global = data_max + data_range * 0.05
    else:
        y_min_global, y_max_global = 0, 1

    # Create each subplot
    for col_idx, (start_year, end_year) in enumerate(periods):
        ax = axes[col_idx]

        # Prepare data for each clique size
        for clique_size, clique_key in [(5, 'clique_5'), ('full', 'clique_full')]:
            # Collect y-values for this clique size
            y_values = []
            for train_w in training_windows:
                value = plot_data[testing_window][col_idx][train_w][clique_key]
                y_values.append(value if value is not None else np.nan)

            y_values = np.array(y_values)

            # Use evenly spaced x-positions for uniform spacing
            x_positions = np.arange(len(training_windows))

            # Define plotting style
            if clique_size == 5:
                color = 'blue'
                marker = 'o'
                linestyle = '-'
                label = 'Clique Size = 5'
            else:  # full
                color = 'grey'
                marker = 's'
                linestyle = '--'
                label = 'Full Network'

            # Plot line (only for valid data points)
            valid_mask = ~np.isnan(y_values)
            if np.any(valid_mask):
                ax.plot(x_positions[valid_mask], y_values[valid_mask],
                       label=label, color=color, marker=marker,
                       linestyle=linestyle, linewidth=2, markersize=6, zorder=5)

        # Configure subplot
        ax.set_title(f'{start_year}-{end_year}', fontsize=20)
        ax.set_xlabel('Training Window Size', fontsize=20)

        # Set y-label only for first subplot
        if col_idx == 0:
            ax.set_ylabel(
                f'{metric_type.capitalize()}\n(Test Window = {testing_window})',
                fontsize=20
            )

        # Set x-axis ticks
        ax.set_xticks(np.arange(len(training_windows)))
        ax.set_xticklabels([str(tw) for tw in training_windows],
                          rotation=45, ha='right', fontsize=20)

        # Set y-limits
        ax.set_ylim(y_min_global, y_max_global)
        ax.tick_params(axis='y', labelsize=10)

    return fig, axes


def finalize_stability_plot(fig, metric_type, testing_window):
    """
    Add legend, title, and final adjustments.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure object
    metric_type : str
        'turnover' or 'leverage'
    testing_window : int
        Testing window size
    """
    # Create legend
    legend_handles = [
        plt.Line2D([0], [0], color='blue', marker='o', linestyle='-',
                  markersize=6, label='Clique Size = 5'),
        plt.Line2D([0], [0], color='grey', marker='s', linestyle='--',
                  markersize=6, label='Full Network')
    ]

    fig.legend(handles=legend_handles, loc='lower center', ncol=2,
              bbox_to_anchor=(0.5, 0.01), fontsize=20, frameon=False)

    # Add title
    fig.suptitle(
        f'{metric_type.capitalize()} for Different Training Windows\n'
        f'(Testing Window = {testing_window})',
        fontsize=20, y=0.98
    )

    # Adjust layout
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])


# ========================
# Main Execution
# ========================

def main():
    """
    Main execution function for stability analysis.
    """
    print("=" * 60)
    print(f"Portfolio Stability Analysis: {ANALYSIS_TYPE.upper()}")
    print("=" * 60)
    print(f"Testing Window: {TESTING_WINDOWS[0]}")
    print(f"Training Windows: {TRAINING_WINDOWS}")
    print(f"Periods: {PERIODS}")
    print(f"Comparing: Clique Size 5 vs. Full Network")
    print("=" * 60)

    # Load and calculate metrics
    print("\nStep 1: Loading data and calculating metrics...")
    plot_data = load_stability_data(
        TESTING_WINDOWS[0],
        TRAINING_WINDOWS,
        PERIODS,
        CLIQUE_SIZES_FOCUSED,
        metric_type=ANALYSIS_TYPE
    )

    # Create visualization
    print("\nStep 2: Creating visualization...")
    fig, axes = create_stability_lineplot(
        plot_data,
        TESTING_WINDOWS[0],
        TRAINING_WINDOWS,
        PERIODS,
        metric_type=ANALYSIS_TYPE
    )

    # Finalize plot
    print("\nStep 3: Finalizing plot...")
    finalize_stability_plot(fig, ANALYSIS_TYPE, TESTING_WINDOWS[0])

    # Display
    print("\nDisplaying plot...")
    plt.show()

    print("\n✓ Analysis complete!")

if __name__ == "__main__":
    main()
