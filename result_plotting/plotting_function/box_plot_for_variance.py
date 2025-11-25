import matplotlib.pyplot as plt
import numpy as np
import json
import os

# Utility functions from utils.py
def list_all_file(target_dir = os.getcwd()):
    all_result_file_name = []
    all_sub_directory = []
    for filename in os.listdir(target_dir):
        if filename[:4]=='test':
            file_path = os.path.join(target_dir, filename)
            all_sub_directory.append(file_path)
    for dir in all_sub_directory:
        for filename in os.listdir(dir):
            if filename[-4:] == 'json':
                all_result_file_name.append(filename)
    all_result_file_name = list(set(all_result_file_name))
    return all_sub_directory, all_result_file_name

def find_target_file(all_sub_directory, target_name):
    result_list = []
    ct = 0
    for i in range(len(all_sub_directory)):
        test_path = os.path.join(all_sub_directory[i],target_name)
        try:
            with open(test_path, 'r') as file:
                loaded_dict = json.load(file)
                result_list.append(loaded_dict)
                ct+=1
        except:
            pass
    return result_list

# Configuration for testing=20 only
lmda = '0'
clique_size_list = [2, 3, 5, 'full', 'equal']
period = [[2006,2010],[2010,2014],[2015,2019],[2019,2023]]
training_window = 150
testing_window = 20  # Only analyzing testing=20
data_file = 'nasdaq.csv'
data_dict = {}
all_sub_directory, all_result_file_name = list_all_file('testing=%d/sum_up_folder_%d_%d/'%(testing_window,training_window,testing_window))

# Iterate over the periods to load data
for i in range(len(period)):
    start = period[i][0]
    end = period[i][1]
    # Convert start to a string if it's a tuple or a non-hashable type
    start = str(start)
    end = str(end)
    
    if start not in data_dict:
        data_dict[start] = {clique_size: [] for clique_size in clique_size_list}
    
    for clique_size in clique_size_list:
        data_dict[start][clique_size] = {'return':[],'weight':[]}
        
        # Build the file name based on clique size
        if clique_size == 'full':
            title = f"training={training_window};clique_size=2;lmda={lmda};{start} to {end};method={clique_size},file={data_file}_%d.json"%training_window
        elif clique_size == 'equal':
            title = f"training={training_window};clique_size=2;lmda={clique_size};{start} to {end};method={clique_size},file={data_file}_%d.json"%training_window
        else:
            title = f"training={training_window};clique_size={clique_size};lmda={lmda};{start} to {end};method=mean,file={data_file}_%d.json"%training_window
        
        target_name = title
        result_list = find_target_file(all_sub_directory, target_name)
        
        temp = []
        for re in result_list:
            if 'return' in re and isinstance(re['return'], list):
                # Check data format and convert to float if needed
                returns = re['return']
                for val in returns:
                    if isinstance(val, (int, float)) and not np.isnan(val):
                        temp.append(float(val))
                    elif isinstance(val, str):
                        try:
                            temp.append(float(val))
                        except (ValueError, TypeError):
                            pass  # Skip invalid values
        
        data_dict[start][clique_size] = temp  # Store all individual returns for boxplot

print("Data loading completed.")
# Calculate actual data range for y-limits with better fitting
all_values = []
for start_year in data_dict:
    for clique_size in data_dict[start_year]:
        if isinstance(data_dict[start_year][clique_size], list):
            all_values.extend(data_dict[start_year][clique_size])

if all_values:
    data_min = min(all_values)
    data_max = max(all_values)
    data_range = data_max - data_min
    print(f"Data range: {data_min:.4f} to {data_max:.4f}")
    
    # Use smaller padding for better fit
    y_min = data_min - data_range * 0.05
    y_max = data_max + data_range * 0.05
    
    # Ensure minimum range for visibility
    if data_range < 1e-6:
        y_min = data_min - 0.001
        y_max = data_max + 0.001
else:
    y_min, y_max = -0.037, 0.037


clique_colors = {
    2: 'lightblue',
    3: 'lightgreen',
    5: 'lightcoral',
    'full': '#000000',  # Dark slate gray
    'equal': '#2F4F4F'  # Orange for 'equal' benchmark
}

clique_size_list = ['equal',2,3,5,'full']
# Number of time periods
num_periods = len(period)

# Create a single row layout for testing=20 only
fig, axs = plt.subplots(1, num_periods, figsize=(8 * num_periods, 10))
if num_periods == 1:
    axs = [axs]  # Ensure axs is iterable even with a single subplot

# Loop through each period (only one row now)
for col_idx, period_range in enumerate(period):
    ax = axs[col_idx]
    start = str(period_range[0])
    end = str(period_range[1])

    # Collect data and positions
    period_data = []
    positions = []
    for j, clique_size in enumerate(clique_size_list):
        data = data_dict[start][clique_size]
        if isinstance(data, list) and len(data) > 0:
            period_data.append(data)
            positions.append(j + 1)  # boxplot positions start at 1
    
    if not period_data:
        ax.text(0.5, 0.5, f'No data available for {start}-{end}', 
                transform=ax.transAxes, ha='center', va='center', fontsize=16)
        continue

    # Create boxplot
    box_parts = ax.boxplot(period_data, positions=positions, widths=0.7,
                           patch_artist=True, showmeans=False, showfliers=False)

    # Color each box by clique size
    for patch, j in zip(box_parts['boxes'], range(len(clique_size_list))):
        clique_size = clique_size_list[j]
        patch.set_facecolor(clique_colors[clique_size])
        patch.set_edgecolor('black')
        patch.set_alpha(0.8)
        patch.set_linewidth(1.5)

    # Style medians, whiskers, caps
    for element in ['medians', 'whiskers', 'caps']:
        for line in box_parts[element]:
            line.set_color('black')
            line.set_linewidth(2)

    # X and Y settings
    ax.set_xticks(positions)
    ax.set_xticklabels([f'{size}' for size in clique_size_list], fontsize=20)
    ax.set_ylabel('Return', fontsize=20)
    ax.set_xlabel('Clique Size', fontsize=20)
    ax.set_ylim(y_min, y_max)

    # Set title for each subplot (time range)
    ax.set_title(f'{start} - {end}', fontsize=20)

# Add a title to the single row
title_text = f"Training = {training_window}, Testing = {testing_window}"
if num_periods > 0:
    axs[0].annotate(title_text, xy=(0, 0.5), xytext=(-axs[0].yaxis.labelpad - 5, 0),
                     xycoords=axs[0].yaxis.label, textcoords='offset points',
                     ha='right', va='center', fontsize=20, rotation=90)

# Common legend
handles = [plt.Line2D([0], [0], color=clique_colors[size], lw=10) for size in clique_size_list]
labels = ['Equal Weight', 'Clique Size = 2', 'Clique Size = 3', 'Clique Size = 5', 'Full Network']

legend = fig.legend(handles, labels, loc='lower center',
                    fontsize=20, framealpha=0.9, ncol=len(clique_size_list),
                    bbox_to_anchor=(0.5, 0.01))

# Adjust layout
plt.tight_layout()
plt.subplots_adjust(top=0.92, bottom=0.1)

# Super title
fig.suptitle(f'Boxplots of Return by Clique Size and Time Period', fontsize=20, weight='bold')

# Show plot
plt.show()