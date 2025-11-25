import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import centralized configuration and utilities
from config import config
from utils.data_loader import list_all_files, find_target_file
from utils.plotting import get_data_path, calculate_y_limits


# ========================
# Configuration
# ========================

# Use ALL clique sizes for comprehensive analysis
PERIODS = config.PERIODS
CLIQUE_SIZES = config.CLIQUE_SIZES  # [2, 3, 5, 'full', 'equal']
TRAINING_WINDOW = config.DEFAULT_TRAINING_WINDOW
TESTING_WINDOW = config.DEFAULT_TESTING_WINDOW
DATA_FILE = config.DATA_FILE
LAMBDA_VALUE = config.LAMBDA_VALUE
CLIQUE_COLORS = config.CLIQUE_COLORS


# ========================
# Step 1: Data Loading
# ========================

def load_return_data_all_sizes(training_window, testing_window, periods, clique_sizes):
    """
    Load return data for ALL clique sizes across all periods.

    This function loads data for the comprehensive analysis including:
    - Clique sizes 2, 3, 5 (sparse networks)
    - Full network (dense)
    - Equal weight (baseline)

    Parameters
    ----------
    training_window : int
        Training window size
    testing_window : int
        Testing window size
    periods : list of [int, int]
        List of [start_year, end_year] pairs
    clique_sizes : list
        List of all clique sizes to analyze

    Returns
    -------
    data_dict : dict
        Nested dictionary: data_dict[start_year][clique_size] = list of returns
    """
    # Get the data directory path
    folder_path = get_data_path(training_window, testing_window)

    # Discover all test subdirectories and files
    all_sub_directory, all_result_file_name = list_all_files(folder_path)

    if not all_sub_directory:
        print(f"Warning: No test directories found in {folder_path}")
        print("Please check that the data directory exists and contains test results")
        return {}

    print(f"Found {len(all_sub_directory)} test runs")

    # Initialize data structure
    data_dict = {}

    # Iterate over each time period
    for period in periods:
        start_year, end_year = period
        start_str = str(start_year)
        end_str = str(end_year)

        # Initialize dictionary for this period
        if start_str not in data_dict:
            data_dict[start_str] = {}

        # Iterate over each clique size
        for clique_size in clique_sizes:
            print(f"Loading data: {start_year}-{end_year}, clique_size={clique_size}")

            # Build the filename using standard naming convention
            target_filename = config.get_result_filename(
                training_window, clique_size, LAMBDA_VALUE,
                start_year, end_year,
                'mean' if clique_size not in ['full', 'equal'] else clique_size,
                DATA_FILE
            )

            # Load data from all test runs for this configuration
            result_list = find_target_file(all_sub_directory, target_filename)

            # Extract and clean return data
            returns = []
            for run_data in result_list:
                if 'return' in run_data and isinstance(run_data['return'], list):
                    # Extract valid numeric returns
                    for val in run_data['return']:
                        if isinstance(val, (int, float)) and not np.isnan(val):
                            returns.append(float(val))

            # Store the cleaned data
            data_dict[start_str][clique_size] = returns
            print(f"  Loaded {len(returns)} return observations from {len(result_list)} runs")

    return data_dict


# ========================
# Step 2: Create Visualization
# ========================

def create_return_boxplots_all(data_dict, periods, clique_sizes, y_limits):
    """
    Create boxplot visualization of returns for ALL clique sizes.

    This creates a comprehensive comparison showing:
    - Equal weight (baseline with no optimization)
    - Clique sizes 2, 3, 5 (increasing network complexity)
    - Full network (maximum complexity)

    Parameters
    ----------
    data_dict : dict
        Return data organized by period and clique size
    periods : list
        List of time periods
    clique_sizes : list
        List of all clique sizes
    y_limits : tuple
        (y_min, y_max) for y-axis limits

    Returns
    -------
    fig, axs : matplotlib objects
        Figure and axes objects
    """
    num_periods = len(periods)
    y_min, y_max = y_limits

    # Create figure with subplots
    fig, axs = plt.subplots(1, num_periods, figsize=(8 * num_periods, 10))

    # Ensure axs is iterable even with single subplot
    if num_periods == 1:
        axs = [axs]

    # Define plot order: equal weight first, then numerical sizes, then full
    plot_order = ['equal', 2, 3, 5, 'full']

    # Create each subplot
    for col_idx, (start_year, end_year) in enumerate(periods):
        ax = axs[col_idx]
        start_str = str(start_year)

        # Collect data for this period
        period_data = []
        positions = []
        valid_clique_sizes = []

        for j, clique_size in enumerate(plot_order):
            if clique_size not in data_dict[start_str]:
                continue

            data = data_dict[start_str][clique_size]

            # Only include non-empty data
            if isinstance(data, list) and len(data) > 0:
                period_data.append(data)
                positions.append(j + 1)
                valid_clique_sizes.append(clique_size)

        # Create boxplot if we have data
        if period_data:
            # Create the boxplot
            box_parts = ax.boxplot(
                period_data,
                positions=positions,
                widths=0.7,
                patch_artist=True,
                showmeans=False,
                showfliers=False
            )

            # Customize colors for each box
            for patch, clique_size in zip(box_parts['boxes'], valid_clique_sizes):
                patch.set_facecolor(CLIQUE_COLORS[clique_size])
                patch.set_edgecolor('black')
                patch.set_alpha(0.8)
                patch.set_linewidth(1.5)

            # Customize median lines, whiskers, and caps
            for element in ['medians', 'whiskers', 'caps']:
                for line in box_parts[element]:
                    line.set_color('black')
                    line.set_linewidth(2)
        else:
            # Show message if no data available
            ax.text(0.5, 0.5, f'No data available for {start_year}-{end_year}',
                   transform=ax.transAxes, ha='center', va='center',
                   fontsize=16, color='gray')

        # Set x-axis
        if positions:
            ax.set_xticks(positions)
            ax.set_xticklabels([str(size) for size in valid_clique_sizes], fontsize=24)

        # Set y-axis
        ax.set_ylabel('Return', fontsize=26)
        ax.set_xlabel('Clique Size', fontsize=26)
        ax.set_ylim(y_min, y_max)

        # Set title
        ax.set_title(f'{start_year} - {end_year}', fontsize=26)

    return fig, axs


# ========================
# Step 3: Add Legend and Titles
# ========================

def finalize_plot(fig, clique_sizes, training_window, testing_window):
    """
    Add legend, title, and final adjustments to the plot.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure object
    clique_sizes : list
        List of clique sizes (for legend)
    training_window : int
        Training window size (for title)
    testing_window : int
        Testing window size (for title)
    """
    # Create legend
    # Order to match plot
    legend_order = ['equal', 2, 3, 5, 'full']
    legend_labels = {
        'equal': 'Equal Weight',
        2: 'Clique Size = 2',
        3: 'Clique Size = 3',
        5: 'Clique Size = 5',
        'full': 'Full Network'
    }

    handles = [plt.Line2D([0], [0], color=CLIQUE_COLORS[size], lw=10)
               for size in legend_order if size in clique_sizes]
    labels = [legend_labels[size] for size in legend_order if size in clique_sizes]

    fig.legend(handles, labels,
               loc='lower center',
               fontsize=24,
               framealpha=0.9,
               ncol=len(handles),
               bbox_to_anchor=(0.5, 0.01))

    # Add super title
    fig.suptitle(
        f'Boxplots of Return by Clique Size and Time Period\n'
        f'(Testing Window = {testing_window})',
        fontsize=34,
        weight='bold'
    )

    # Adjust layout to prevent overlap
    plt.tight_layout()
    plt.subplots_adjust(top=0.92, bottom=0.12)


# ========================
# Main Execution
# ========================

def main():
    """
    Main execution function.

    This orchestrates the entire analysis workflow:
    1. Load data for all clique sizes
    2. Calculate visualization parameters
    3. Create plots
    4. Display results
    """
    print("=" * 60)
    print("Comprehensive Return Boxplot Analysis (All Clique Sizes)")
    print("=" * 60)
    print(f"Training Window: {TRAINING_WINDOW}")
    print(f"Testing Window: {TESTING_WINDOW}")
    print(f"Periods: {PERIODS}")
    print(f"Clique Sizes: {CLIQUE_SIZES}")
    print("=" * 60)

    # Step 1: Load data
    print("\nStep 1: Loading data...")
    data_dict = load_return_data_all_sizes(TRAINING_WINDOW, TESTING_WINDOW, PERIODS, CLIQUE_SIZES)

    if not data_dict:
        print("Error: No data loaded. Exiting.")
        return

    # Step 2: Calculate y-limits
    print("\nStep 2: Calculating plot parameters...")
    y_limits = calculate_y_limits(data_dict)

    # Step 3: Create visualization
    print("\nStep 3: Creating visualization...")
    fig, axs = create_return_boxplots_all(data_dict, PERIODS, CLIQUE_SIZES, y_limits)

    # Step 4: Finalize plot
    print("\nStep 4: Finalizing plot...")
    finalize_plot(fig, CLIQUE_SIZES, TRAINING_WINDOW, TESTING_WINDOW)

    # Display
    print("\nDisplaying plot...")
    plt.show()

    print("\n✓ Analysis complete!")



if __name__ == "__main__":
    main()
