import nbformat as nbf
import os
import sys

# Read the Python file
with open('annotations/polygon_cleanup.py', 'r') as f:
    content = f.read()

# Create a new notebook
nb = nbf.v4.new_notebook()

# Add markdown cell: Title and Introduction
nb.cells.append(nbf.v4.new_markdown_cell("""# COCO Annotation Cleaning Tool

This notebook provides functionalities for cleaning and optimizing COCO-format annotations, including:
1. Cleaning and simplifying polygon annotations
2. Visualization and metric analysis
3. Detection and display of invalid and extreme cases

**Note:** RLE annotation processing is handled in `fix_rle_annotation.py`. This tool mainly focuses on polygon annotation optimization."""))

# Add code cell: Imports and utility function
imports = """# Import all necessary libraries and utility functions
import os
import sys
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use('inline')  # Use inline backend for Jupyter
import matplotlib.pyplot as plt
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from shapely.geometry import Polygon
from copy import deepcopy
from tqdm import tqdm
import random
from pathlib import Path
from matplotlib.gridspec import GridSpec
from typing import List, Dict, Any, Tuple, Optional
from count_points import count_points_in_ann
# from IPython.display import display, clear_output

# Ensure images are displayed correctly in the notebook
%matplotlib inline
plt.ioff()  # Turn off interactive mode
matplotlib.rcParams['figure.max_open_warning'] = 0  # Disable figure open warning"""
nb.cells.append(nbf.v4.new_code_cell(imports))

# Add code cell: Class definitions
class_definitions = content.split('def clean_coco_annotations')[0].strip()
nb.cells.append(nbf.v4.new_code_cell(class_definitions))

# Add code cell: clean_coco_annotations function
def_index = content.find('def clean_coco_annotations')
main_index = content.find('if __name__ == "__main__":')
clean_coco_func = content[def_index:main_index].strip()
nb.cells.append(nbf.v4.new_code_cell(clean_coco_func))

# Add code cell: Configuration
config = """# Configuration for annotation cleaning and visualization
config = {
    # Input/output paths
    'input_json': 'annotations/siom-polytool-annotated-v0-50imgs/output_fixed.json',  # Input COCO JSON file
    'output_json': 'annotations/output/annotations_polytool.json',  # Output COCO JSON file
    'images_dir': '../dataset_siom_v0_unannotated/',  # Image directory
    
    # Polygon processing parameters
    'min_polygon_area': 100,  # Minimum polygon area; polygons smaller than this will be filtered
    'max_hole_area': 50,  # Maximum hole area; holes larger than this will be kept
    'simplification_factor': 0.005,  # Simplification factor; higher values mean more simplification
    
    # Visualization parameters
    'num_samples': 5,  # Number of samples for visualization
    'start_id': 1,  # Start image ID for comparison
    'end_id': 5,  # End image ID for comparison
    'specific_ids': None,  # List of specific image IDs, e.g., "1,2,3,4,5"
    'show_comparison': True,  # Whether to show comparison plots
    'images_per_group': 5,  # Number of images per group in visualization
    'save_invalid': True,  # Whether to visualize invalid annotations
    'save_extreme_cases': True  # Whether to visualize extreme cases
}

# Usage examples:
# 1. Process a specific range of images:
# config['start_id'] = 1
# config['end_id'] = 5
#
# 2. Process specific image IDs:
# config['specific_ids'] = "1,2,3,4,5"
#
# 3. Adjust polygon processing parameters:
# config['min_polygon_area'] = 200  # Increase minimum area threshold
# config['simplification_factor'] = 0.01  # Increase simplification
#
# 4. Adjust visualization parameters:
# config['images_per_group'] = 3  # Fewer images per group
"""
nb.cells.append(nbf.v4.new_code_cell(config))

# Add markdown cell: Data processing explanation
nb.cells.append(nbf.v4.new_markdown_cell("""## Data Processing
This cell creates the annotation cleaner instance and processes the dataset, printing summary statistics after cleaning."""))

# Add code cell: Data processing
data_processing = """# Create the annotation cleaner instance
cleaner = PolygonAnnotationCleaner(
    coco_json_path=config['input_json'],
    images_dir=config['images_dir'],
    min_polygon_area=config['min_polygon_area'],
    max_hole_area=config['max_hole_area'],
    simplification_factor=config['simplification_factor']
)

# Process the dataset
print("\nProcessing dataset...")
metrics = cleaner.process_dataset(config['output_json'], config['simplification_factor'])

# Show processing results
print(f"\nProcessing completed!")
print(f"Total annotations: {metrics['total_annotations']}")
print(f"Cleaned annotations: {metrics['cleaned_annotations']}")
print(f"Invalid annotations: {metrics['invalid_annotations']}")

# Calculate average point reduction
valid_reductions = [r for r in metrics['point_reductions'] if r is not None and r >= 0]
if valid_reductions:
    avg_reduction = sum(valid_reductions) / len(valid_reductions)
    print(f"Average point reduction: {avg_reduction:.2f}%")
else:
    print("Average point reduction: 0.00%")"""
nb.cells.append(nbf.v4.new_code_cell(data_processing))

# Add markdown cell: Metrics visualization explanation
nb.cells.append(nbf.v4.new_markdown_cell("""## Metrics Visualization
This cell generates and displays visualizations for point reduction, IoU, and other statistics."""))

# Add code cell: Metrics visualization
metrics_visualization = """# Generate metrics visualization
print("\nGenerating metrics visualization...")
try:
    # Directly display in the notebook
    cleaner.plot_metrics(save_path=None)  # Do not save file, just display
    print("Metrics visualization displayed in the notebook.")
except Exception as e:
    print(f"Error generating metrics visualization: {str(e)}")
    import traceback
    traceback.print_exc()"""
nb.cells.append(nbf.v4.new_code_cell(metrics_visualization))

# Add markdown cell: Comparison visualization explanation
nb.cells.append(nbf.v4.new_markdown_cell("""## Comparison Visualization
This cell generates side-by-side visualizations comparing original and cleaned annotations for selected images."""))

# Add code cell: Comparison visualization
comparison_visualization = """# Generate comparison visualizations
if config['start_id'] is not None or config['end_id'] is not None or config['specific_ids'] is not None:
    print("\nGenerating comparison visualizations...")
    # Handle specific_ids parameter
    specific_ids = None
    if config['specific_ids']:
        specific_ids = [int(id) for id in config['specific_ids'].split(',')]
    
    # Use the cleaner's visualization method
    cleaner.visualize_coco_comparison(
        original_json_path=config['input_json'],
        cleaned_json_path=config['output_json'],
        image_dir=config['images_dir'],
        start_id=config['start_id'],
        end_id=config['end_id'],
        specific_ids=specific_ids,
        max_images_per_row=config['max_images_per_group'] if 'max_images_per_group' in config else 5,
        save_path=None,  # Do not save file, just display
        show_plot=True  # Display in notebook
    )"""
nb.cells.append(nbf.v4.new_code_cell(comparison_visualization))

# Add markdown cell: Invalid annotation visualization explanation
nb.cells.append(nbf.v4.new_markdown_cell("""## Invalid Annotation Visualization
This cell visualizes invalid annotations detected during the cleaning process."""))

# Add code cell: Invalid annotation visualization
invalid_visualization = """# Generate invalid annotation visualizations
if config['save_invalid']:
    print("\nGenerating invalid annotations visualization...")
    cleaner.visualize_invalid_annotations(
        original_json_path=config['input_json'],
        cleaned_json_path=config['output_json'],
        image_dir=config['images_dir'],
        save_path=None,  # Do not save file, just display
        images_per_group=config['images_per_group']
    )
    print("Invalid annotation visualization displayed in the notebook.")"""
nb.cells.append(nbf.v4.new_code_cell(invalid_visualization))

# Add markdown cell: Extreme cases visualization explanation
nb.cells.append(nbf.v4.new_markdown_cell("""## Extreme Cases Visualization
This cell visualizes extreme cases, such as negative point reduction, very few points, or low IoU."""))

# Add code cell: Extreme cases visualization
extreme_cases_visualization = """# Generate extreme cases visualization
if config['save_extreme_cases']:
    print("\nGenerating extreme cases visualization...")
    cleaner.visualize_extreme_cases(
        original_json_path=config['input_json'],
        cleaned_json_path=config['output_json'],
        image_dir=config['images_dir'],
        save_path=None  # Do not save file, just display
    )
    print("Extreme cases visualization displayed in the notebook.")"""
nb.cells.append(nbf.v4.new_code_cell(extreme_cases_visualization))

# Add markdown cell: Usage instructions
usage_instructions = """# Usage Instructions

## 1. Configuration
Edit the `config` dictionary to set:
- Input/output paths: `input_json`, `output_json`, `images_dir`
- Polygon processing parameters: `min_polygon_area`, `max_hole_area`, `simplification_factor`
- Visualization parameters: `start_id`, `end_id`, `specific_ids`, etc.

## 2. Workflow
Run each cell in order:

### 2.1 Data Processing
Processes and simplifies polygon annotations, handles RLE, and prints summary statistics.

### 2.2 Visualization
Run the visualization cells as needed:
- Metrics visualization: Shows statistics like point reduction and IoU
- Comparison visualization: Compares original and cleaned annotations
- Invalid annotation visualization: Shows failed cases
- Extreme cases visualization: Analyzes special/edge cases

## 3. Parameter Tuning
- Adjust `min_polygon_area` and `simplification_factor` for better cleaning results
- Adjust `max_images_per_row` and `images_per_group` for visualization layout

## 4. Notes
- Each visualization step is independent; run as needed
- For large datasets, test on a small sample first
- Saved visualizations help analyze cleaning results

## 5. Troubleshooting
- If you run out of memory, reduce the data size
- If visualizations look wrong, check image paths
- Tune polygon processing parameters for better results
"""
nb.cells.append(nbf.v4.new_markdown_cell(usage_instructions))

# Save notebook
nbf.write(nb, 'annotations/polygon_cleanup.ipynb') 