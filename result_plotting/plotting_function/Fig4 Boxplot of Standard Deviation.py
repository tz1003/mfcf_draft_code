import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import centralized configuration and utilities
from config import config
from utils.data_loader import list_all_files, find_target_file
from utils.metrics import calculate_std_from_returns


# ========================
# Configuration
# ========================

PERIODS = config.PERIODS
CLIQUE_SIZES_FOCUSED = config.CLIQUE_SIZES_FOCUSED  # [5, 'full']
TRAINING_WINDOWS = config.TRAINING_WINDOWS
TESTING_WINDOWS = config.TESTING_WINDOWS
DATA_FILE = config.DATA_FILE
LAMBDA_VALUE = config.LAMBDA_VALUE


# ========================
# Step 1: Load and Process Data
# ========================

def load_std_data(testing_window, training_windows, periods, clique_sizes):
    """
    Load return data and calculate standard deviation distributions.

    This function:
    1. Loads return data for all configurations
    2. Calculates standard deviation for each test run
    3. Organizes the std values for visualization

    The result is a distribution of std values (one per test run) for each
    configuration, allowing us to see:
    - Average risk level (median of distribution)
    - Risk estimation uncertainty (spread of distribution)
    - Differences across methods

    Parameters
    ----------
    testing_window : int
        Testing window size
    training_windows : list of int
        Training window sizes to analyze
    periods : list of [int, int]
        Time periods
    clique_sizes : list
        Clique sizes to compare

    Returns
    -------
    plot_data : dict
        Nested dict: plot_data[test_w][period_idx][train_w][clique_key] = [std1, std2, ...]
    """
    # Initialize data structure
    plot_data = {
        test_w: {
            p_idx: {
                train_w: {
                    'clique_5': [],
                    'clique_full': []
                } for train_w in training_windows
            } for p_idx in range(len(periods))
        } for test_w in [testing_window]
    }

    print("\nLoading standard deviation data...")
    print(f"Testing window: {testing_window}")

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
                # Determine storage key
                clique_key = 'clique_5' if clique_size == 5 else 'clique_full'

                # Build filename
                target_filename = config.get_result_filename(
                    training_window, clique_size, LAMBDA_VALUE,
                    start_year, end_year,
                    'mean' if clique_size != 'full' else 'full',
                    DATA_FILE
                )

                # Load return data from all test runs
                result_list = find_target_file(all_sub_directory, target_filename)

                if result_list:
                    # Calculate standard deviations
                    std_values = calculate_std_from_returns(result_list)

                    # Store the distribution
                    plot_data[testing_window][p_idx][training_window][clique_key] = std_values

                    print(f"      {clique_size}: {len(std_values)} std values, "
                          f"median={np.median(std_values):.6f}")
                else:
                    print(f"      {clique_size}: No data found")

    return plot_data


# ========================
# Step 2: Visualization
# ========================

def create_std_boxplot(plot_data, testing_window, training_windows, periods):
    """
    Create grouped boxplot visualization of standard deviation distributions.

    Each subplot represents one time period.
    Within each subplot, training windows are on the x-axis.
    For each training window, two boxes show the std distribution for
    clique size 5 and full network.

    This visualization reveals:
    - Which method has lower/higher risk
    - How risk changes with training window size
    - Consistency of risk estimation across runs

    Parameters
    ----------
    plot_data : dict
        Data dictionary from load_std_data()
    testing_window : int
        Testing window size
    training_windows : list of int
        Training window sizes
    periods : list
        Time periods

    Returns
    -------
    fig, axes : matplotlib objects
        Figure and axes
    """
    num_periods = len(periods)

    # Create figure
    fig, axes = plt.subplots(1, num_periods, figsize=(20, 6))

    # Ensure axes is iterable
    if num_periods == 1:
        axes = np.array([axes])
    else:
        axes = np.array(axes)

    # Calculate global y-limits
    all_data_points = []
    for p_idx in range(num_periods):
        for train_w in training_windows:
            all_data_points.extend(plot_data[testing_window][p_idx][train_w]['clique_5'])
            all_data_points.extend(plot_data[testing_window][p_idx][train_w]['clique_full'])

    # Filter out NaNs
    all_data_points = [x for x in all_data_points if not np.isnan(x)]

    if all_data_points:
        data_min = min(all_data_points)
        data_max = max(all_data_points)
        data_range = data_max - data_min
        y_min_global = data_min - data_range * 0.05
        y_max_global = data_max + data_range * 0.05

        # Ensure minimum range
        if data_range < 1e-6:
            y_min_global = data_min - 0.001
            y_max_global = data_max + 0.001
    else:
        y_min_global, y_max_global = 0, 1

    # Plotting parameters for grouped boxplots
    group_width = 0.8
    individual_width = 0.35
    spacing_between_boxes = 0.05

    # Calculate group centers (one per training window)
    group_centers = (np.arange(len(training_windows)) *
                    (group_width + 0.2) +
                    (group_width + 0.2) / 2 - group_width / 2)

    # Create each subplot
    for j, (start_year, end_year) in enumerate(periods):
        ax = axes[j]

        # Collect data for plotting
        box_data_to_plot = []
        box_colors = []
        box_positions = []
        median_clique_5 = []
        median_full = []

        # For each training window, create two boxes (clique_5 and full)
        for k, train_w in enumerate(training_windows):
            clique_5_data = plot_data[testing_window][j][train_w]['clique_5']
            clique_full_data = plot_data[testing_window][j][train_w]['clique_full']

            # Calculate positions for the two boxes
            pos_clique_5 = (group_centers[k] - individual_width / 2 -
                           spacing_between_boxes / 2)
            pos_clique_full = (group_centers[k] + individual_width / 2 +
                              spacing_between_boxes / 2)

            # Add clique_5 box if data available
            if clique_5_data:
                box_data_to_plot.append(clique_5_data)
                box_colors.append('blue')
                box_positions.append(pos_clique_5)
                median_clique_5.append(np.median(clique_5_data))
            else:
                median_clique_5.append(np.nan)

            # Add full network box if data available
            if clique_full_data:
                box_data_to_plot.append(clique_full_data)
                box_colors.append('grey')
                box_positions.append(pos_clique_full)
                median_full.append(np.median(clique_full_data))
            else:
                median_full.append(np.nan)

        # Create boxplots
        if box_data_to_plot:
            bp = ax.boxplot(
                box_data_to_plot,
                positions=box_positions,
                widths=individual_width,
                patch_artist=True,
                sym='',  # No outlier symbols
                manage_ticks=False
            )

            # Apply colors
            for patch, color in zip(bp['boxes'], box_colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            # Add lines connecting medians
            valid_clique_5_x = [gc for gc, val in zip(group_centers, median_clique_5)
                               if not np.isnan(val)]
            valid_clique_5_y = [val for val in median_clique_5 if not np.isnan(val)]
            if valid_clique_5_x:
                ax.plot(valid_clique_5_x, valid_clique_5_y,
                       color='blue', linestyle='-', marker='o',
                       markersize=4, zorder=5, label='_nolegend_')

            valid_full_x = [gc for gc, val in zip(group_centers, median_full)
                           if not np.isnan(val)]
            valid_full_y = [val for val in median_full if not np.isnan(val)]
            if valid_full_x:
                ax.plot(valid_full_x, valid_full_y,
                       color='grey', linestyle='-', marker='o',
                       markersize=4, zorder=5, label='_nolegend_')

            # Set x-axis
            ax.set_xticks(group_centers)
            ax.set_xticklabels([str(tw) for tw in training_windows])
        else:
            # No data message
            ax.text(0.5, 0.5, 'No data available for this period',
                   transform=ax.transAxes, ha='center', va='center',
                   fontsize=20, color='gray')

        # Configure subplot
        ax.set_title(f'{start_year}-{end_year}', fontsize=20)
        ax.set_xlabel('Training Window Size', fontsize=20)

        # Y-label only for first subplot
        if j == 0:
            ax.set_ylabel(
                f'Testing Window = {testing_window}\nStd of Return',
                fontsize=20
            )

        # Set limits
        ax.set_ylim(y_min_global, y_max_global)
        ax.tick_params(axis='x', labelsize=10, rotation=45)
        ax.tick_params(axis='y', labelsize=10)

    return fig, axes


def finalize_std_plot(fig, testing_window):
    """
    Add legend, title, and final adjustments.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure object
    testing_window : int
        Testing window size
    """
    # Create legend
    legend_handles = [
        plt.Line2D([0], [0], marker='s', color='w', label='Clique Size = 5',
                  markerfacecolor='blue', markersize=12),
        plt.Line2D([0], [0], marker='s', color='w', label='Full Network',
                  markerfacecolor='grey', markersize=12)
    ]

    fig.legend(handles=legend_handles, loc='lower center', ncol=2,
              bbox_to_anchor=(0.5, 0.01), fontsize=20, frameon=False)

    # Add title
    fig.suptitle(
        f'Standard Deviation of Return by Network Structure and Time Period\n'
        f'(Testing = {testing_window})',
        fontsize=20, y=0.98
    )

    # Adjust layout
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])


# ========================
# Main Execution
# ========================

def main():
    """
    Main execution function for standard deviation analysis.
    """
    print("=" * 60)
    print("Standard Deviation Distribution Analysis")
    print("=" * 60)
    print(f"Testing Window: {TESTING_WINDOWS[0]}")
    print(f"Training Windows: {TRAINING_WINDOWS}")
    print(f"Periods: {PERIODS}")
    print(f"Comparing: Clique Size 5 vs. Full Network")
    print("=" * 60)

    # Load data and calculate std distributions
    print("\nStep 1: Loading data and calculating standard deviations...")
    plot_data = load_std_data(
        TESTING_WINDOWS[0],
        TRAINING_WINDOWS,
        PERIODS,
        CLIQUE_SIZES_FOCUSED
    )

    # Create visualization
    print("\nStep 2: Creating visualization...")
    fig, axes = create_std_boxplot(
        plot_data,
        TESTING_WINDOWS[0],
        TRAINING_WINDOWS,
        PERIODS
    )

    # Finalize plot
    print("\nStep 3: Finalizing plot...")
    finalize_std_plot(fig, TESTING_WINDOWS[0])

    # Display
    print("\nDisplaying plot...")
    plt.show()

    print("\n✓ Analysis complete!")


if __name__ == "__main__":
    main()
