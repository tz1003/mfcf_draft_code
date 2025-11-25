"""
plot_helpers.py - Common Plotting Utilities

This module provides reusable plotting functions and styling configurations
to maintain consistency across all visualizations.

Key Functions:
- setup_plot_style(): Configure matplotlib with consistent styling
- create_legend(): Generate standardized legends
- save_figure(): Save figures with consistent settings

Teaching Note:
Good visualization is crucial for communicating research findings.
These utilities help maintain professional, consistent plots across all analyses.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Tuple, Optional


def setup_plot_style(style: str = 'default') -> None:
    """
    Configure matplotlib with consistent styling for all plots.

    This ensures all plots have a professional, consistent appearance
    without needing to set parameters in every script.

    Parameters
    ----------
    style : str, default='default'
        Plot style to use. Options:
        - 'default': Clean, professional style
        - 'presentation': Larger fonts for presentations
        - 'paper': Style suitable for academic papers

    Examples
    --------
    >>> setup_plot_style('presentation')
    >>> # All subsequent plots will use presentation style
    """
    if style == 'presentation':
        plt.rcParams.update({
            'font.size': 14,
            'axes.labelsize': 16,
            'axes.titlesize': 18,
            'xtick.labelsize': 14,
            'ytick.labelsize': 14,
            'legend.fontsize': 14,
            'figure.titlesize': 20
        })
    elif style == 'paper':
        plt.rcParams.update({
            'font.size': 10,
            'axes.labelsize': 11,
            'axes.titlesize': 12,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
            'legend.fontsize': 10,
            'figure.titlesize': 14,
            'font.family': 'serif'
        })
    else:  # default
        plt.rcParams.update({
            'font.size': 12,
            'axes.labelsize': 14,
            'axes.titlesize': 16,
            'xtick.labelsize': 12,
            'ytick.labelsize': 12,
            'legend.fontsize': 12,
            'figure.titlesize': 18
        })


def create_legend(fig: plt.Figure, labels: List[str], colors: List[str],
                  location: str = 'lower center',
                  ncol: Optional[int] = None,
                  **kwargs) -> plt.Legend:
    """
    Create a standardized legend for the figure.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to add legend to
    labels : list of str
        Legend labels
    colors : list of str
        Colors corresponding to each label
    location : str, default='lower center'
        Legend location
    ncol : int, optional
        Number of columns. If None, uses len(labels)
    **kwargs
        Additional arguments passed to fig.legend()

    Returns
    -------
    legend : matplotlib.legend.Legend
        The created legend object

    Examples
    --------
    >>> fig, ax = plt.subplots()
    >>> # ... plotting code ...
    >>> create_legend(fig, ['A', 'B'], ['red', 'blue'])
    """
    if ncol is None:
        ncol = len(labels)

    # Create dummy handles for legend
    handles = [plt.Line2D([0], [0], color=color, lw=10) for color in colors]

    # Default kwargs
    default_kwargs = {
        'loc': location,
        'ncol': ncol,
        'framealpha': 0.9,
        'bbox_to_anchor': (0.5, 0.01) if location == 'lower center' else None
    }

    # Merge with user-provided kwargs
    default_kwargs.update(kwargs)

    return fig.legend(handles, labels, **default_kwargs)


def setup_grouped_boxplot_positions(num_groups: int, num_boxes_per_group: int,
                                     group_width: float = 0.8,
                                     box_width: float = 0.35,
                                     spacing: float = 0.05) -> Tuple[np.ndarray, List[float]]:
    """
    Calculate positions for grouped boxplots.

    This is useful for creating side-by-side boxplots comparing different
    categories at each x-axis position.

    Parameters
    ----------
    num_groups : int
        Number of groups (x-axis positions)
    num_boxes_per_group : int
        Number of boxes in each group
    group_width : float, default=0.8
        Total width allocated for each group
    box_width : float, default=0.35
        Width of individual boxes
    spacing : float, default=0.05
        Spacing between boxes within a group

    Returns
    -------
    group_centers : numpy.ndarray
        X-coordinates for group centers (for x-tick placement)
    box_positions : list of float
        X-coordinates for all boxes

    Examples
    --------
    >>> # Create 5 groups, each with 2 boxes (e.g., clique_5 vs full)
    >>> centers, positions = setup_grouped_boxplot_positions(5, 2)
    >>> # Use centers for x-tick placement
    >>> # Use positions for boxplot positions parameter
    """
    # Calculate center positions for each group
    group_centers = np.arange(num_groups) * (group_width + 0.2)

    # Calculate individual box positions
    box_positions = []
    for i in range(num_groups):
        group_center = group_centers[i]

        # Calculate offset from center for each box in the group
        total_box_width = num_boxes_per_group * box_width + (num_boxes_per_group - 1) * spacing
        start_offset = -total_box_width / 2 + box_width / 2

        for j in range(num_boxes_per_group):
            position = group_center + start_offset + j * (box_width + spacing)
            box_positions.append(position)

    return group_centers, box_positions


def calculate_y_limits(data_points: List[float],
                       padding_factor: float = 0.05,
                       min_range: float = 1e-6) -> Tuple[float, float]:
    """
    Calculate appropriate y-axis limits for better data visualization.

    This ensures plots are well-fitted to the data without excessive whitespace,
    while maintaining readability.

    Parameters
    ----------
    data_points : list of float
        All data points that will be plotted
    padding_factor : float, default=0.05
        Fraction of data range to add as padding (5% on each side)
    min_range : float, default=1e-6
        Minimum range to ensure visibility for near-constant data

    Returns
    -------
    y_min : float
        Lower y-axis limit
    y_max : float
        Upper y-axis limit

    Examples
    --------
    >>> data = [0.001, 0.002, 0.003, 0.002, 0.0015]
    >>> y_min, y_max = calculate_y_limits(data)
    >>> ax.set_ylim(y_min, y_max)
    """
    # Filter out NaN values
    valid_data = [x for x in data_points if not np.isnan(x)]

    if not valid_data:
        return 0, 1  # Default range if no valid data

    data_min = min(valid_data)
    data_max = max(valid_data)
    data_range = data_max - data_min

    # Handle near-constant data
    if data_range < min_range:
        y_min = data_min - min_range / 2
        y_max = data_max + min_range / 2
    else:
        # Add padding proportional to data range
        padding = data_range * padding_factor
        y_min = data_min - padding
        y_max = data_max + padding

    return y_min, y_max


def save_figure(fig: plt.Figure, filename: str,
                dpi: int = 300,
                bbox_inches: str = 'tight',
                **kwargs) -> None:
    """
    Save figure with consistent high-quality settings.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save
    filename : str
        Output filename (can include path)
    dpi : int, default=300
        Resolution in dots per inch (300 is publication quality)
    bbox_inches : str, default='tight'
        Bounding box setting ('tight' removes extra whitespace)
    **kwargs
        Additional arguments passed to fig.savefig()

    Examples
    --------
    >>> fig, ax = plt.subplots()
    >>> # ... plotting code ...
    >>> save_figure(fig, 'output/my_plot.png')
    >>> save_figure(fig, 'output/my_plot.pdf', dpi=600)  # Higher res PDF
    """
    default_kwargs = {
        'dpi': dpi,
        'bbox_inches': bbox_inches,
        'facecolor': 'white',
        'edgecolor': 'none'
    }

    # Merge with user kwargs
    default_kwargs.update(kwargs)

    fig.savefig(filename, **default_kwargs)
    print(f"Figure saved: {filename}")


def add_value_labels(ax: plt.Axes, bars,
                     format_string: str = '{:.2f}',
                     fontsize: int = 10,
                     rotation: int = 0) -> None:
    """
    Add value labels on top of bars in a bar chart.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes containing the bars
    bars
        Bar container returned by ax.bar()
    format_string : str, default='{:.2f}'
        Format string for labels
    fontsize : int, default=10
        Font size for labels
    rotation : int, default=0
        Label rotation in degrees

    Examples
    --------
    >>> bars = ax.bar(x, heights)
    >>> add_value_labels(ax, bars, format_string='{:.3f}')
    """
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., height,
                format_string.format(height),
                ha='center', va='bottom',
                fontsize=fontsize, rotation=rotation)


def create_color_palette(n_colors: int,
                         palette: str = 'default') -> List[str]:
    """
    Generate a color palette for plots.

    Parameters
    ----------
    n_colors : int
        Number of colors needed
    palette : str, default='default'
        Color palette name:
        - 'default': Professional blue-based palette
        - 'colorblind': Colorblind-friendly palette
        - 'pastel': Soft pastel colors

    Returns
    -------
    colors : list of str
        List of color codes

    Examples
    --------
    >>> colors = create_color_palette(5, 'colorblind')
    >>> for i, color in enumerate(colors):
    ...     ax.plot(x, y[i], color=color)
    """
    palettes = {
        'default': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'],
        'colorblind': ['#0173b2', '#de8f05', '#029e73', '#cc78bc', '#ca9161',
                       '#949494', '#ece133', '#56b4e9'],
        'pastel': ['lightblue', 'lightgreen', 'lightcoral', 'lightyellow',
                   'lightpink', 'lightgray', 'lightcyan']
    }

    selected_palette = palettes.get(palette, palettes['default'])

    # Repeat if needed
    while len(selected_palette) < n_colors:
        selected_palette.extend(selected_palette)

    return selected_palette[:n_colors]


# ========================
# Teaching Example
# ========================

if __name__ == "__main__":
    """
    Example usage of plotting utilities.

    This demonstrates how to use these helper functions to create
    consistent, professional-looking plots.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    print("=" * 60)
    print("Plot Helpers Demo")
    print("=" * 60)

    # Example 1: Setup plot style
    print("\n1. Setting up plot style...")
    setup_plot_style('default')

    # Example 2: Create a simple plot with legend
    print("2. Creating sample plot...")
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.linspace(0, 10, 100)
    colors = create_color_palette(3, 'colorblind')

    for i, color in enumerate(colors):
        y = np.sin(x + i)
        ax.plot(x, y, color=color, label=f'Series {i+1}', linewidth=2)

    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.set_title('Sample Plot with Helper Functions')

    # Add legend
    create_legend(fig, [f'Series {i+1}' for i in range(3)],
                  colors, fontsize=12)

    plt.tight_layout()
    print("✓ Plot created successfully")

    # Example 3: Calculate y-limits
    print("\n3. Calculating optimal y-limits...")
    data = [0.5, 0.7, 0.6, 0.8, 0.55]
    y_min, y_max = calculate_y_limits(data)
    print(f"   Data range: {min(data):.2f} to {max(data):.2f}")
    print(f"   Y-limits: {y_min:.2f} to {y_max:.2f}")

    print("\n✓ Demo completed!")
    plt.show()
