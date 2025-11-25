import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import centralized configuration
from config import config
from utils.data_loader import list_all_files, find_target_file
from utils.metrics import calculate_leverage, calculate_turnover


# ========================
# Configuration
# ========================

# Time periods for analysis
PERIODS = config.PERIODS

# Network structures to compare
STRUCTURES = ['2', '3', '5', 'full network']

# Color scheme for time periods (lighter colors for better visibility)
PERIOD_COLORS = ['lightcoral', 'lightskyblue', 'lightgreen', 'plum']

# Default parameters for data loading
TRAINING_WINDOW = config.DEFAULT_TRAINING_WINDOW
TESTING_WINDOW = config.DEFAULT_TESTING_WINDOW
DATA_FILE = config.DATA_FILE
LAMBDA_VALUE = config.LAMBDA_VALUE


# ========================
# Step 1: Data Loading
# ========================

def load_stability_metrics(training_window, testing_window, periods):
    """
    Load and calculate turnover and leverage metrics for all configurations.

    This function loads weight data and calculates both metrics for each
    combination of time period and network structure.

    Parameters
    ----------
    training_window : int
        Training window size
    testing_window : int
        Testing window size
    periods : list of [int, int]
        Time periods to analyze

    Returns
    -------
    turnover_data : dict
        Dictionary mapping structure -> list of turnover values (one per period)
    leverage_data : dict
        Dictionary mapping structure -> list of leverage values (one per period)
    """
    # Initialize data structures
    turnover_data = {str(s): [] for s in [2, 3, 5]}
    turnover_data['full network'] = []

    leverage_data = {str(s): [] for s in [2, 3, 5]}
    leverage_data['full network'] = []

    # Get data directory
    folder_path = f'testing={testing_window}/sum_up_folder_{training_window}_{testing_window}/'
    all_sub_directory, _ = list_all_files(folder_path)

    if not all_sub_directory:
        print(f"Warning: No test directories found in {folder_path}")
        return turnover_data, leverage_data

    print(f"\nLoading stability metrics...")
    print(f"Found {len(all_sub_directory)} test runs\n")

    # Load data for each period and structure
    for period_idx, (start_year, end_year) in enumerate(periods):
        print(f"Period {start_year}-{end_year}:")

        # Process each network structure
        for clique_size in [2, 3, 5, 'full']:
            # Determine the key for data storage
            if clique_size == 'full':
                data_key = 'full network'
            else:
                data_key = str(clique_size)

            # Build filename
            target_filename = config.get_result_filename(
                training_window, clique_size, LAMBDA_VALUE,
                start_year, end_year,
                'mean' if clique_size != 'full' else 'full',
                DATA_FILE
            )

            # Load weight data
            result_list = find_target_file(all_sub_directory, target_filename)

            if result_list:
                # Calculate metrics
                turnover_val = calculate_turnover(result_list)
                leverage_val = calculate_leverage(result_list)

                turnover_data[data_key].append(turnover_val)
                leverage_data[data_key].append(leverage_val)

                print(f"  {data_key}: turnover={turnover_val:.4f}, leverage={leverage_val:.4f}")
            else:
                # No data found - append NaN
                turnover_data[data_key].append(np.nan)
                leverage_data[data_key].append(np.nan)
                print(f"  {data_key}: No data found")

        print()

    return turnover_data, leverage_data


# ========================
# Step 2: Visualization with Broken Axis
# ========================

def setup_broken_axis(ax_top, ax_bottom):
    """
    Configure the broken axis appearance.

    This function hides the spines between the two axes and adds
    diagonal break lines to indicate the discontinuity.

    Parameters
    ----------
    ax_top : matplotlib.axes.Axes
        Top axis (for full network values)
    ax_bottom : matplotlib.axes.Axes
        Bottom axis (for clique size values)
    """
    # Hide the spines between the axes
    ax_top.spines['bottom'].set_visible(False)
    ax_bottom.spines['top'].set_visible(False)
    ax_top.xaxis.tick_top()
    ax_top.tick_params(labeltop=False)
    ax_bottom.xaxis.tick_bottom()

    # Draw the break lines (diagonal slashes)
    d = 0.01  # Size of diagonal lines
    kwargs = dict(transform=ax_top.transAxes, color='k', clip_on=False)
    ax_top.plot((-d, +d), (-d, +d), **kwargs)        # top-left diagonal
    ax_top.plot((1-d, 1+d), (-d, +d), **kwargs)      # top-right diagonal

    kwargs.update(transform=ax_bottom.transAxes)
    ax_bottom.plot((-d, +d), (1-d, 1+d), **kwargs)   # bottom-left diagonal
    ax_bottom.plot((1-d, 1+d), (1-d, 1+d), **kwargs) # bottom-right diagonal


def create_stability_scatter_plot(turnover_data, leverage_data, periods):
    """
    Create scatter plot with broken y-axis for stability metrics.

    This creates a sophisticated visualization with:
    - Side-by-side plots for turnover and leverage
    - Broken y-axis to handle scale differences
    - Color-coded by time period

    Parameters
    ----------
    turnover_data : dict
        Turnover values by structure
    leverage_data : dict
        Leverage values by structure
    periods : list
        Time periods for color coding

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure object
    """
    # Create figure
    fig = plt.figure(figsize=(14, 6))

    # Create subplots with broken y-axis using gridspec
    # Left side: Turnover (2 rows)
    gs1 = gridspec.GridSpec(2, 1, height_ratios=[1, 1], hspace=0.05)
    gs1.update(left=0.1, right=0.45)

    # Right side: Leverage (2 rows)
    gs2 = gridspec.GridSpec(2, 1, height_ratios=[1, 1], hspace=0.05)
    gs2.update(left=0.55, right=0.9)

    # Create axes - top for full network, bottom for clique sizes
    ax1_top = plt.subplot(gs1[0])      # Turnover - full network
    ax1_bottom = plt.subplot(gs1[1])   # Turnover - clique sizes
    ax2_top = plt.subplot(gs2[0])      # Leverage - full network
    ax2_bottom = plt.subplot(gs2[1])   # Leverage - clique sizes

    # Setup broken axis formatting
    setup_broken_axis(ax1_top, ax1_bottom)
    setup_broken_axis(ax2_top, ax2_bottom)

    # X-axis positions and labels
    x_positions = range(len(STRUCTURES))
    x_labels = STRUCTURES

    # Plot Turnover data
    for i, period in enumerate(periods):
        period_label = f'{period[0]}-{period[1]}'

        # Plot on top axis (full network)
        if not np.isnan(turnover_data['full network'][i]):
            ax1_top.scatter(
                3,  # Position for full network
                turnover_data['full network'][i],
                color=PERIOD_COLORS[i],
                s=80,
                edgecolor='black',
                label=period_label if i < len(periods) else None
            )

        # Plot on bottom axis (clique sizes 2, 3, 5)
        for j, structure in enumerate(['2', '3', '5']):
            if not np.isnan(turnover_data[structure][i]):
                ax1_bottom.scatter(
                    j,
                    turnover_data[structure][i],
                    color=PERIOD_COLORS[i],
                    s=80,
                    edgecolor='black'
                )

    # Plot Leverage data
    for i, period in enumerate(periods):
        # Plot on top axis (full network)
        if not np.isnan(leverage_data['full network'][i]):
            ax2_top.scatter(
                3,  # Position for full network
                leverage_data['full network'][i],
                color=PERIOD_COLORS[i],
                s=80,
                edgecolor='black'
            )

        # Plot on bottom axis (clique sizes 2, 3, 5)
        for j, structure in enumerate(['2', '3', '5']):
            if not np.isnan(leverage_data[structure][i]):
                ax2_bottom.scatter(
                    j,
                    leverage_data[structure][i],
                    color=PERIOD_COLORS[i],
                    s=80,
                    edgecolor='black'
                )

    # Configure axes
    # Set x-ticks and labels
    for ax in [ax1_bottom, ax2_bottom]:
        ax.set_xticks(range(len(STRUCTURES)))
        ax.set_xticklabels(STRUCTURES)

    # Hide x-tick labels in top plots
    for ax in [ax1_top, ax2_top]:
        ax.set_xticks(range(len(STRUCTURES)))
        ax.set_xticklabels([''] * len(STRUCTURES))

    # Set x-limits
    for ax in [ax1_top, ax1_bottom, ax2_top, ax2_bottom]:
        ax.set_xlim(-0.5, len(STRUCTURES) - 0.5)

    # Set titles and labels
    ax1_top.set_title('Turnover across Structures', fontsize=14, weight='bold')
    ax2_top.set_title('Leverage across Structures', fontsize=14, weight='bold')

    # Y-labels
    ax1_top.set_ylabel('Turnover\n(Full Network)', fontsize=10)
    ax1_bottom.set_ylabel('Turnover\n(Clique Sizes)', fontsize=10)
    ax2_top.set_ylabel('Leverage\n(Full Network)', fontsize=10)
    ax2_bottom.set_ylabel('Leverage\n(Clique Sizes)', fontsize=10)

    # Calculate and set y-limits based on actual data
    # For turnover
    turnover_full_vals = [v for v in turnover_data['full network'] if not np.isnan(v)]
    turnover_clique_vals = []
    for s in ['2', '3', '5']:
        turnover_clique_vals.extend([v for v in turnover_data[s] if not np.isnan(v)])

    if turnover_full_vals:
        t_full_min, t_full_max = min(turnover_full_vals), max(turnover_full_vals)
        t_full_range = t_full_max - t_full_min
        ax1_top.set_ylim(t_full_min - t_full_range*0.1, t_full_max + t_full_range*0.1)

    if turnover_clique_vals:
        t_clique_min, t_clique_max = min(turnover_clique_vals), max(turnover_clique_vals)
        t_clique_range = t_clique_max - t_clique_min
        ax1_bottom.set_ylim(t_clique_min - t_clique_range*0.1, t_clique_max + t_clique_range*0.1)

    # For leverage
    leverage_full_vals = [v for v in leverage_data['full network'] if not np.isnan(v)]
    leverage_clique_vals = []
    for s in ['2', '3', '5']:
        leverage_clique_vals.extend([v for v in leverage_data[s] if not np.isnan(v)])

    if leverage_full_vals:
        l_full_min, l_full_max = min(leverage_full_vals), max(leverage_full_vals)
        l_full_range = l_full_max - l_full_min
        ax2_top.set_ylim(l_full_min - l_full_range*0.1, l_full_max + l_full_range*0.1)

    if leverage_clique_vals:
        l_clique_min, l_clique_max = min(leverage_clique_vals), max(leverage_clique_vals)
        l_clique_range = l_clique_max - l_clique_min
        ax2_bottom.set_ylim(l_clique_min - l_clique_range*0.1, l_clique_max + l_clique_range*0.1)

    # Add shared x-labels at the bottom
    fig.text(0.27, 0.02, 'Structure', ha='center', fontsize=12)
    fig.text(0.72, 0.02, 'Structure', ha='center', fontsize=12)

    # Create legend with time periods
    period_labels = [f'{p[0]}-{p[1]}' for p in periods]
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w',
                  markerfacecolor=PERIOD_COLORS[i],
                  label=period_labels[i],
                  markersize=10, markeredgecolor='black')
        for i in range(len(periods))
    ]

    fig.legend(handles=legend_elements, loc='upper right',
              title='Period', bbox_to_anchor=(0.95, 0.95), fontsize=10)

    # Remove grid
    for ax in [ax1_top, ax1_bottom, ax2_top, ax2_bottom]:
        ax.grid(False)

    return fig


# ========================
# Main Execution
# ========================

def main():
    """
    Main execution function for stability scatter plot analysis.
    """
    print("=" * 60)
    print("Stability Metrics Scatter Plot (Broken Axis)")
    print("=" * 60)
    print(f"Training Window: {TRAINING_WINDOW}")
    print(f"Testing Window: {TESTING_WINDOW}")
    print(f"Periods: {PERIODS}")
    print(f"Structures: {STRUCTURES}")
    print("=" * 60)

    # Step 1: Load data and calculate metrics
    print("\nStep 1: Loading data and calculating stability metrics...")
    turnover_data, leverage_data = load_stability_metrics(
        TRAINING_WINDOW,
        TESTING_WINDOW,
        PERIODS
    )

    # Step 2: Create visualization
    print("\nStep 2: Creating scatter plot with broken axis...")
    fig = create_stability_scatter_plot(turnover_data, leverage_data, PERIODS)

    # Display
    print("\nDisplaying plot...")
    plt.show()

    print("\n✓ Analysis complete!")



if __name__ == "__main__":
    main()
