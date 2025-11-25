"""
network_plotting_complete.py

Complete network plotting script combining MFCF algorithm with advanced visualization.
Includes customizable parameters, academic-friendly colors, and reduced center crowding.
Based on NetworkFigureExample.pdf styling.

Features:
- Full MFCF pipeline integrated
- Professional color palette
- Customizable layout parameters  
- Reduced center crowding
- Publication-quality output (600 DPI PDF + 300 DPI PNG)
- Academic paper ready styling
"""

import sys
import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import random

# Add core_code to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
core_code_dir = os.path.join(current_dir, "../../../core_code")
sys.path.append(core_code_dir)

from markowirtz_networks import generate_cov_mfcf, correlation_from_covariance
from MFCF_main import MFCF_Forest
from gain_function import gf_sumsquares_gen


# ======================================================================
# NETWORK GRAPH CONSTRUCTION
# ======================================================================

def build_network_from_cliques(cliques, adjacency_matrix, ticker_names=None):
    """
    Build network graph:
    - Edges drawn for every nonzero value in adjacency/precision matrix
    - Cliques used ONLY to assign each node a primary clique
    """
    # Convert adjacency matrix to numpy
    if isinstance(adjacency_matrix, pd.DataFrame):
        adj = adjacency_matrix.values
    else:
        adj = adjacency_matrix

    n = adj.shape[0]

    # Initialize graph
    G = nx.Graph()

    # Node names
    if ticker_names is None:
        ticker_names = [f"Node_{i}" for i in range(n)]

    for i in range(n):
        G.add_node(i, name=ticker_names[i])

    # Add edges from adjacency matrix
    for i in range(n):
        for j in range(i+1, n):
            w = adj[i, j]
            if w != 0 and not np.isnan(w):
                G.add_edge(i, j, weight=abs(w))

    # Primary clique assignment
    node_to_clique = {}

    # Clean clique arrays
    cleaned = []
    for cl in cliques:
        nodes = cl[~np.isnan(cl)].astype(int)
        cleaned.append(nodes)

    for node in range(n):
        assigned = False
        for idx, nodes in enumerate(cleaned):
            if node in nodes:
                node_to_clique[node] = idx
                assigned = True
                break
        if not assigned:
            node_to_clique[node] = -1  # belongs to no clique

    return G, node_to_clique


def assign_node_styles(G, node_to_clique):
    """
    Assign color and shapes based on primary clique membership.
    Uses colors inspired by NetworkFigureExample.pdf for academic papers.
    """
    # Professional color palette inspired by NetworkFigureExample.pdf
    color_palette = [
        '#4A90E2',  # Professional Blue
        '#F5A623',  # Warm Orange  
        '#7ED321',  # Fresh Green
        '#D0021B',  # Clear Red
        '#9013FE',  # Rich Purple
        '#50E3C2',  # Teal/Cyan
        '#B8E986',  # Light Green
        '#FF6B9D',  # Pink
        '#C4C4C4',  # Professional Gray
        '#417505',  # Dark Green
        '#BD10E0',  # Magenta
        '#F8E71C',  # Bright Yellow
        '#8B572A',  # Brown
        '#9B9B9B',  # Medium Gray
        '#FF9500',  # Bright Orange
        '#5AC8FA',  # Light Blue
    ]

    shape_palette = ['o', 's', '^', 'D', 'v', '<', '>', 'p', '*', 'h', 'H', '8']

    unique_cliques = sorted(set(node_to_clique.values()))

    clique_to_color = {}
    clique_to_shape = {}

    for k, c in enumerate(unique_cliques):
        clique_to_color[c] = color_palette[k % len(color_palette)]
        clique_to_shape[c] = shape_palette[k % len(shape_palette)]

    node_colors = []
    node_shapes = []

    for node in G.nodes():
        c = node_to_clique[node]
        node_colors.append(clique_to_color[c])
        node_shapes.append(clique_to_shape[c])

    clique_info = {
        'cliques': unique_cliques,
        'colors': [clique_to_color[c] for c in unique_cliques],
        'shapes': [clique_to_shape[c] for c in unique_cliques],
        'counts': [sum(1 for x in node_to_clique.values() if x == c)
                   for c in unique_cliques]
    }

    return node_colors, node_shapes, clique_info


# ======================================================================
# LAYOUT OPTIMIZATION FOR REDUCED CENTER CROWDING
# ======================================================================

def spread_layout_from_center(pos, spread_factor=1.5, min_distance=0.1):
    """
    Post-process layout to reduce center crowding by pushing nodes apart.
    
    Parameters
    ----------
    pos : dict
        Node positions from layout algorithm
    spread_factor : float
        How much to spread nodes (1.0 = no change, >1.0 = spread more)
    min_distance : float  
        Minimum distance between any two nodes
    """
    # Convert to numpy arrays for easier manipulation
    nodes = list(pos.keys())
    positions = np.array([pos[node] for node in nodes])
    
    # Find center of mass
    center = np.mean(positions, axis=0)
    
    # Move nodes away from center
    for i, node in enumerate(nodes):
        # Vector from center to node
        vec = positions[i] - center
        # Increase distance from center
        new_vec = vec * spread_factor
        pos[node] = center + new_vec
    
    # Ensure minimum distance between nodes (simplified for performance)
    for i, node1 in enumerate(nodes):
        for j, node2 in enumerate(nodes[i+1:i+20], i+1):  # Only check nearby nodes
            if j >= len(nodes):
                break
            dist = np.linalg.norm(np.array(pos[node1]) - np.array(pos[node2]))
            if dist < min_distance:
                # Push nodes apart
                midpoint = (np.array(pos[node1]) + np.array(pos[node2])) / 2
                direction1 = np.array(pos[node1]) - midpoint
                direction2 = np.array(pos[node2]) - midpoint
                
                # Normalize and scale
                if np.linalg.norm(direction1) > 0:
                    direction1 = direction1 / np.linalg.norm(direction1) * min_distance/2
                if np.linalg.norm(direction2) > 0:
                    direction2 = direction2 / np.linalg.norm(direction2) * min_distance/2
                    
                pos[node1] = midpoint + direction1
                pos[node2] = midpoint + direction2
    
    return pos


def get_optimized_layout(G, spread_factor=1.8, min_distance=0.15):
    """
    Generate optimized layout to reduce center crowding.
    """
    try:
        # Spring layout with stronger repulsion to spread nodes
        pos = nx.spring_layout(G, seed=42, k=3.0, iterations=100, threshold=1e-4)
    except:
        try:
            # Kamada-Kawai with larger scale as fallback
            pos = nx.kamada_kawai_layout(G, scale=3.0)
        except:
            # Final fallback
            pos = nx.circular_layout(G)
    
    # Post-process to spread nodes from center
    return spread_layout_from_center(pos, spread_factor=spread_factor, min_distance=min_distance)


# ======================================================================
# NETWORK VISUALIZATION
# ======================================================================

def plot_network(G, node_colors, node_shapes, ticker_names,
                 title="Financial Network", figsize=(15, 12),
                 node_size=200, font_size=5, spread_factor=1.8, min_distance=0.15,
                 save_path=None):
    """
    Plot network with professional styling matching NetworkFigureExample.pdf
    """
    pos = get_optimized_layout(G, spread_factor=spread_factor, min_distance=min_distance)

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")

    # Draw edges with styling similar to NetworkFigureExample.pdf
    nx.draw_networkx_edges(
        G, pos,
        alpha=0.4,              # More visible like the example
        width=0.8,
        edge_color="#666666",   # Darker gray like the example
        ax=ax
    )

    # Draw nodes by shape with professional colors
    unique_shapes = list(set(node_shapes))
    nodes_list = list(G.nodes())

    for shape in unique_shapes:
        shape_nodes = [n for n, s in zip(nodes_list, node_shapes) if s == shape]
        shape_colors = [node_colors[nodes_list.index(n)] for n in shape_nodes]

        nx.draw_networkx_nodes(
            G, pos,
            nodelist=shape_nodes,
            node_color=shape_colors,
            node_shape=shape,
            node_size=node_size,
            edgecolors="black",     # Black borders like the example
            linewidths=1.0,         # Clean border width
            ax=ax
        )

    # Add labels with proper formatting
    labels = {i: ticker_names[i] for i in G.nodes()}
    nx.draw_networkx_labels(
        G, pos, labels,
        font_size=font_size,
        font_weight="bold",
        ax=ax
    )

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=600, bbox_inches="tight", facecolor="white")

    return fig, ax


# ======================================================================
# COMPLETE PIPELINE
# ======================================================================

def create_network_from_data(return_matrix, ticker_names, ct_control,
                             method='mean', title="Financial Network",
                             spread_factor=1.8, min_distance=0.15,
                             save_path=None):
    """
    Complete pipeline: MFCF → precision matrix → graph → visualization
    """
    print("Running MFCF algorithm...")
    training_window = len(return_matrix)

    sample_mean, cov, adj_matrix = generate_cov_mfcf(
        return_matrix,
        training_window,
        ct_control=ct_control,
        method=method
    )

    print("Extracting network structure...")
    W = correlation_from_covariance(np.array(cov)) ** 2
    cliques, separators, peo, tree = MFCF_Forest(
        W, ct_control, gf_sumsquares_gen
    )

    print("Building network graph...")
    G, node_to_clique = build_network_from_cliques(
        cliques, adj_matrix, ticker_names
    )

    print("Assigning node styles...")
    node_colors, node_shapes, clique_info = assign_node_styles(
        G, node_to_clique
    )

    print("Creating visualization...")
    fig, ax = plot_network(
        G, node_colors, node_shapes, ticker_names,
        title=title,
        spread_factor=spread_factor,
        min_distance=min_distance,
        save_path=save_path
    )

    # Print statistics
    print(f"Network Statistics:")
    print(f"  Nodes: {G.number_of_nodes()}")
    print(f"  Edges: {G.number_of_edges()}")
    print(f"  Cliques: {len(clique_info['cliques'])}")
    print(f"  Density: {nx.density(G):.4f}")

    return fig, G, cliques, clique_info


# ======================================================================
# DATA LOADING UTILITIES
# ======================================================================

def find_nasdaq_file():
    """Find nasdaq.csv file in the project structure"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Try different relative paths
    possible_paths = [
        os.path.join(current_dir, "nasdaq.csv"),
        os.path.join(current_dir, "../nasdaq.csv"),
        os.path.join(current_dir, "../../nasdaq.csv"),
        os.path.join(current_dir, "../../../nasdaq.csv"),
        os.path.join(current_dir, "../../../core_code/nasdaq.csv"),
        # Try absolute paths based on typical project structure
        "/mnt/c/users/zt010/Desktop/result analysis/result analysis/core_code/nasdaq.csv"
    ]
    
    for path in possible_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path):
            print(f"Found nasdaq.csv at: {abs_path}")
            return abs_path
    
    raise FileNotFoundError(f"nasdaq.csv not found. Tried paths: {possible_paths}")


def prepare_data(data_file, start_year='2010', end_year='2014', 
                 trading_days=200, n_stocks=100):
    """
    Load and prepare stock return data
    """
    df = pd.read_csv(data_file)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df[(df['Date'] > f"{start_year}-01-01") & 
            (df['Date'] < f"{end_year}-01-01")]
    df = df.dropna(axis=1)
    
    ticker_names = [col for col in df.columns if col != 'Date']
    df = df.drop(['Date'], axis=1)
    
    # Calculate returns
    return_rate_matrix = df / df.shift(1) - 1
    return_rate_matrix = return_rate_matrix.iloc[1:].reset_index(drop=True)
    
    print(f"Total available trading days: {len(return_rate_matrix)}")
    print(f"Total available stocks: {len(return_rate_matrix.columns)}")
    
    # Select the LAST 'trading_days' days (most recent data)
    if len(return_rate_matrix) > trading_days:
        return_rate_matrix = return_rate_matrix.iloc[-trading_days:]
        print(f"Using last {trading_days} trading days")
    else:
        print(f"Using all {len(return_rate_matrix)} available trading days")
    
    return_rate_matrix = return_rate_matrix.reset_index(drop=True)
    
    # Randomly sample n_stocks
    random.seed(42)
    if len(return_rate_matrix.columns) > n_stocks:
        selected_cols = random.sample(return_rate_matrix.columns.tolist(), n_stocks)
        return_rate_matrix = return_rate_matrix[selected_cols]
        ticker_names = selected_cols
        print(f"Randomly sampled {n_stocks} stocks")
    else:
        print(f"Using all {len(ticker_names)} available stocks")
    
    return return_rate_matrix, ticker_names


# ======================================================================
# EXAMPLE FUNCTIONS
# ======================================================================

def example_single_network(clique_size=5, start_year='2019', end_year='2023', 
                           n_stocks=100, spread_factor=1.8, min_distance=0.15):
    """
    Create single network example
    """
    print("\\nCreating single network with professional styling...")
    
    data_file = find_nasdaq_file()
    returns, ticker_names = prepare_data(
        data_file, start_year=start_year, end_year=end_year, 
        trading_days=300, n_stocks=n_stocks
    )
    
    ct_control = {
        'max_clique_size': clique_size,
        'min_clique_size': 2,
        'threshold': 0.0,
        'coordination_num': np.inf,
        'drop_sep': False,
    }
    
    print(f"Building network with {len(ticker_names)} stocks...")
    
    fig, G, cliques, clique_info = create_network_from_data(
        return_matrix=returns,
        ticker_names=ticker_names,
        ct_control=ct_control,
        method='mean',
        title=f"Financial Network ({start_year}-{end_year}, Clique Size {clique_size})",
        spread_factor=spread_factor,
        min_distance=min_distance,
        save_path=f"./single_network_{start_year}_{end_year}_clique{clique_size}.pdf"
    )
    
    print("Single network created successfully!")
    return fig, G, cliques, clique_info


def example_comparison_networks(trading_days=200, n_stocks=100, clique_sizes=None, 
                               start_year='2010', end_year='2014',
                               spread_factor=1.8, min_distance=0.15):
    """
    Create multiple networks for comparison across different clique sizes
    """
    print("\\n" + "="*60)
    print("Creating Network Comparison with Professional Styling")
    print("="*60)
    print(f"Parameters: trading_days={trading_days}, n_stocks={n_stocks}")
    print(f"Time period: {start_year}-{end_year}")
    
    if clique_sizes is None:
        clique_sizes = [2, 5, 10]
    
    print(f"Clique sizes to compare: {clique_sizes}")
    
    # Load and prepare data
    data_file = find_nasdaq_file()
    returns, ticker_names = prepare_data(
        data_file, start_year=start_year, end_year=end_year,
        trading_days=trading_days, n_stocks=n_stocks
    )
    
    # Create subplot layout with proper spacing
    n_cliques = len(clique_sizes)
    fig, axes = plt.subplots(1, n_cliques, figsize=(10 * n_cliques, 10), 
                            facecolor='white')
    
    # Handle single subplot case
    if n_cliques == 1:
        axes = [axes]
    
    results = []
    
    for idx, clique_size in enumerate(clique_sizes):
        print(f"\\n{'='*40}")
        print(f"Processing clique size {clique_size}")
        print(f"{'='*40}")
        
        ct_control = {
            'max_clique_size': clique_size,
            'min_clique_size': 1,
            'threshold': 0.0,
            'coordination_num': np.inf,
            'drop_sep': False,
        }
        
        # Run MFCF algorithm
        print("Running MFCF algorithm...")
        training_window = len(returns)
        sample_mean, cov, adj_matrix = generate_cov_mfcf(
            returns, training_window, ct_control=ct_control, method='mean'
        )
        
        # Get network structure
        print("Extracting network structure...")
        W = np.array(correlation_from_covariance(np.array(cov))**2)
        cliques, separators, peo, tree = MFCF_Forest(W, ct_control, gf_sumsquares_gen)
        
        # Build network graph
        print("Building network graph...")
        G, node_to_clique = build_network_from_cliques(cliques, adj_matrix, ticker_names)
        
        # Assign node styles
        node_colors, node_shapes, clique_info = assign_node_styles(G, node_to_clique)
        
        # Plot on the subplot
        ax = axes[idx]
        
        # Get optimized layout
        pos = get_optimized_layout(G, spread_factor=spread_factor, min_distance=min_distance)
        
        # Draw edges with professional styling
        nx.draw_networkx_edges(
            G, pos,
            alpha=0.4,
            width=0.8,
            edge_color="#666666",
            ax=ax
        )
        
        # Draw nodes by shape with professional colors
        unique_shapes = list(set(node_shapes))
        for shape in unique_shapes:
            shape_nodes = [node for node, s in zip(G.nodes(), node_shapes) if s == shape]
            shape_colors = [node_colors[list(G.nodes()).index(node)] for node in shape_nodes]
            
            nx.draw_networkx_nodes(
                G, pos,
                nodelist=shape_nodes,
                node_color=shape_colors,
                node_shape=shape,
                node_size=200,
                edgecolors="black",
                linewidths=1.0,
                ax=ax
            )
        
        # Add labels
        labels = {i: ticker_names[i] for i in G.nodes()}
        nx.draw_networkx_labels(
            G, pos, labels,
            font_size=5,
            font_weight="bold",
            ax=ax
        )
        
        # Set title and formatting
        ax.set_title(
            f"Max Clique Size = {clique_size}\\n"
            f"Nodes: {len(G.nodes())}, Edges: {len(G.edges())}",
            fontsize=14, fontweight='bold', pad=20
        )
        ax.axis('off')
        
        # Store results
        results.append({
            'clique_size': clique_size,
            'graph': G,
            'cliques': cliques,
            'separators': separators,
            'node_colors': node_colors,
            'node_shapes': node_shapes,
            'clique_info': clique_info
        })
        
        print(f"Network built: {len(G.nodes())} nodes, {len(G.edges())} edges")
        print(f"Number of cliques: {len([c for c in cliques if not np.isnan(c).all()])}")
    
    plt.suptitle(
        f"Financial Networks Comparison\\n"
        f"Period: {start_year}-{end_year}, Trading Days: {trading_days}, Stocks: {n_stocks}",
        fontsize=16, fontweight='bold', y=0.98
    )
    
    plt.tight_layout()
    
    # Save with publication quality
    save_path = f"./network_comparison_{start_year}_{end_year}_{trading_days}d_{n_stocks}s.pdf"
    png_path = f"./network_comparison_{start_year}_{end_year}_{trading_days}d_{n_stocks}s.png"
    
    plt.savefig(save_path, dpi=600, bbox_inches="tight", facecolor="white", 
                edgecolor="none", format='pdf')
    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white",
                edgecolor="none", format='png')
    
    print(f"\\nPublications saved as:")
    print(f"  PDF (high-res): {save_path}")
    print(f"  PNG (medium-res): {png_path}")
    
    # Print summary statistics
    print("\\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    for result in results:
        cs = result['clique_size']
        n_nodes = len(result['graph'].nodes())
        n_edges = len(result['graph'].edges())
        n_cliques = len([c for c in result['cliques'] if not np.isnan(c).all()])
        print(f"Clique Size {cs:2d}: {n_nodes:3d} nodes, {n_edges:3d} edges, {n_cliques:2d} cliques")
    
    return fig, results


# ======================================================================
# MAIN EXECUTION
# ======================================================================

if __name__ == "__main__":
    # =======================================================
    # Customizable Parameters - Edit these values directly
    # =======================================================
    
    # OPTION 1: Single network example
    run_single_example = False
    
    # OPTION 2: Multiple networks comparison  
    run_comparison = True
    
    # =======================================================
    # Analysis Parameters
    # =======================================================
    
    # Data parameters
    TRADING_DAYS = 200        # Number of trading days to use
    N_STOCKS = 100            # Number of stocks to analyze
    START_YEAR = '2010'       # Start year for analysis
    END_YEAR = '2014'         # End year for analysis
    
    # Network parameters
    CLIQUE_SIZES = [2, 3, 5]  # Max clique sizes to compare
    SINGLE_CLIQUE_SIZE = 5    # For single network example
    
    # Layout parameters for reducing center crowding
    SPREAD_FACTOR = 1.8       # How much to spread nodes (1.0=no change, 2.0=double spread)
    MIN_DISTANCE = 0.15       # Minimum distance between nodes (0.1=close, 0.2=far apart)
    
    # =======================================================
    # Execute Examples
    # =======================================================
    
    print("🎨 Professional Network Plotting with MFCF Algorithm")
    print("=" * 60)
    print("Features:")
    print("✅ NetworkFigureExample.pdf color styling")
    print("✅ Reduced center crowding")
    print("✅ Publication-quality output (600 DPI)")
    print("✅ Customizable layout parameters")
    print("=" * 60)
    
    if run_single_example:
        print("\\n🔍 Running single network example...")
        fig_single, G_single, cliques_single, info_single = example_single_network(
            clique_size=SINGLE_CLIQUE_SIZE,
            start_year=START_YEAR,
            end_year=END_YEAR,
            n_stocks=N_STOCKS,
            spread_factor=SPREAD_FACTOR,
            min_distance=MIN_DISTANCE
        )
        plt.show()
    
    if run_comparison:
        print("\\n📊 Running network comparison...")
        print(f"Configuration:")
        print(f"  - Trading Days: {TRADING_DAYS}")
        print(f"  - Number of Stocks: {N_STOCKS}")
        print(f"  - Clique Sizes: {CLIQUE_SIZES}")
        print(f"  - Time Period: {START_YEAR}-{END_YEAR}")
        print(f"  - Layout: Spread Factor {SPREAD_FACTOR}, Min Distance {MIN_DISTANCE}")
        
        fig_comparison, results = example_comparison_networks(
            trading_days=TRADING_DAYS,
            n_stocks=N_STOCKS,
            clique_sizes=CLIQUE_SIZES,
            start_year=START_YEAR,
            end_year=END_YEAR,
            spread_factor=SPREAD_FACTOR,
            min_distance=MIN_DISTANCE
        )
        
        plt.show()
    
    if not run_single_example and not run_comparison:
        print("❌ No examples selected. Set run_single_example=True or run_comparison=True")
    
    print("\\n✅ Network plotting completed!")