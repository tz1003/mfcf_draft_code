"""
utils package - Utility functions for result analysis

This package contains reusable utility functions for:
- Loading test results from JSON files
- Processing data for analysis
- Common helper functions

By centralizing these utilities, we avoid code duplication and make
the codebase more maintainable.

Note: plot_helpers requires matplotlib. If matplotlib is not available,
only data_loader functions will be accessible.
"""

# Always import data_loader (no external dependencies beyond standard library + numpy)
from .data_loader import list_all_files, find_target_file, load_all_results

# Try to import plot_helpers (requires matplotlib)
try:
    from .plot_helpers import setup_plot_style, create_legend, save_figure
    _PLOTTING_AVAILABLE = True
except ImportError as e:
    _PLOTTING_AVAILABLE = False
    # Define placeholder functions if matplotlib is not available
    def setup_plot_style(*args, **kwargs):
        raise ImportError("matplotlib is required for plotting utilities")
    def create_legend(*args, **kwargs):
        raise ImportError("matplotlib is required for plotting utilities")
    def save_figure(*args, **kwargs):
        raise ImportError("matplotlib is required for plotting utilities")

__all__ = [
    'list_all_files',
    'find_target_file',
    'load_all_results',
    'setup_plot_style',
    'create_legend',
    'save_figure'
]
