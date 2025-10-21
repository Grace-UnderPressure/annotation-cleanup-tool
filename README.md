# COCO Annotation Cleanup Tools

This directory contains comprehensive tools for cleaning, processing, and analyzing COCO format polygon annotations. The main tool is the **Polygon Annotation Cleanup Tool** (`polygon_cleanup.ipynb`), which provides an interactive Jupyter notebook environment for annotation processing.

## 🚀 Main Tool: Polygon Cleanup Notebook

### `polygon_cleanup.ipynb` - Interactive Annotation Cleanup

The primary tool is a comprehensive Jupyter notebook that provides:

- **Interactive Processing**: Step-by-step annotation cleanup with real-time visualization
- **Comprehensive Analysis**: Metrics, comparison views, and problem case identification
- **Parameter Tuning**: Easy adjustment of cleaning parameters with immediate feedback
- **Quality Control**: Detailed reports and visualization of cleaning results

#### Key Features
1. **Polygon Validation & Repair**: Ensures all polygons are closed and valid
2. **Smart Simplification**: Uses Douglas-Peucker algorithm to reduce complexity while preserving shape
3. **Multi-format Support**: Handles both polygon and RLE format annotations
4. **Advanced Cleaning**: Removes small artifacts, fills holes, and connects fragmented segments
5. **Comprehensive Metrics**: Tracks point reduction, IoU scores, and processing statistics

## 📁 Core Code Files

### `polygon_cleanup.py` - Standalone Python Module
- **Class**: `PolygonAnnotationCleaner` - Main cleaning engine
- **Usage**: Can be imported as a module or run from command line
- **Features**: All core cleaning functionality without Jupyter dependencies

### `count_points.py` - Utility Functions
- **Function**: `count_points_in_ann()` - Uniform point counting for both polygon and RLE annotations
- **Purpose**: Provides consistent metrics across different annotation formats

### `polygon_cleanup.py.bak` - Backup File
- **Purpose**: Preserves previous version for reference and rollback

## 🧹 Notes

- `visualization.ipynb` has been removed. All visualization (metrics, before/after comparison, problematic cases) is integrated into `polygon_cleanup.ipynb`.

## 🔧 Usage Options

### Option 1: Interactive Notebook (Recommended)
```bash
# Launch Jupyter and open the notebook
jupyter notebook polygon_cleanup.ipynb
```

**Workflow in Notebook:**
1. **Step 1: Fix RLE annotations (recommended before cleaning)**

    ```python
    # Step 1: Fix RLE Annotations
    from fix_failed_rle_annotations import fix_rle_annotations

    fixed_data, fix_results = fix_rle_annotations(
        input_json='siom-polytool-annotated-v0-50imgs/output.json',
        output_json='siom-polytool-annotated-v0-50imgs/output_fixed.json',
        failed_anns_csv='failed_rle_annotations.csv'
    )

    print("\nFix Results Summary:")
    print(fix_results['status'].value_counts())
    ```

2. **Configuration**: Set input/output paths and processing parameters

```python
    # Configuration for annotation cleaning and visualization
    config = {
        # Input/output paths
        'input_json': 'siom-polytool-annotated-v0-50imgs/output_fixed.json',  # Input COCO JSON file
        'output_json': 'output/annotations_polytool.json',  # Output COCO JSON file
        'images_dir': '../dataset_siom_v0_unannotated/',  # Image directory
        
        # Polygon processing parameters
        'min_polygon_area': 100,  # Minimum polygon area; polygons smaller than this will be filtered
        'max_hole_area': 50,  # Maximum hole area; holes larger than this will be kept
        'simplification_factor': 0.005,  # Simplification factor; higher values mean more simplification
        
        # Visualization parameters
        'num_samples': 10,  # Number of samples for visualization
        'start_id': 10,  # Start image ID for comparison
        'end_id': 20,  # End image ID for comparison
        'specific_ids': None,  # List of specific image IDs, e.g., "1,2,3,4,5"
        'show_comparison': True,  # Whether to show comparison plots
        'images_per_group': 5,  # Number of images per group in visualization
        # 'save_invalid': True,  # Whether to visualize invalid annotations
        # 'save_extreme_cases': True  # Whether to visualize extreme cases
    }
    ```
3. **Data Processing**: Run cleaning pipeline with progress tracking
4. **Visualization**: Review results through multiple visualization options
5. **Analysis**: Examine metrics and identify problem cases
6. **Export**: Save cleaned annotations and analysis reports

### Option 2: Command Line Interface
```bash
python polygon_cleanup.py \
    --input input.json \
    --output cleaned_output.json \
    --images /path/to/images \
    --min-area 100 \
    --max-hole 50 \
    --simplify 0.005
```

### Option 3: Python Module Import
```python
from polygon_cleanup import PolygonAnnotationCleaner

cleaner = PolygonAnnotationCleaner(
    coco_json_path="input.json",
    images_dir="/path/to/images",
    min_polygon_area=100,
    max_hole_area=50,
    simplification_factor=0.005
)

# Process entire dataset
metrics = cleaner.process_dataset("output.json")

# Or process specific annotations
cleaned_ann = cleaner.clean_annotation(annotation)
```

## ⚙️ Configuration Parameters

### Core Processing Parameters
- **`min_polygon_area`**: Minimum area threshold for valid polygons (default: 100)
- **`max_hole_area`**: Maximum area threshold for holes to be filled (default: 50)
- **`simplification_factor`**: Polygon simplification level (default: 0.005)
  - Higher values = more simplification, lower values = more detail preservation
- **`kernel_size`**: Morphological operation kernel size (default: 3)

### Visualization Settings
- **`start_id`/`end_id`**: Image ID range for processing
- **`specific_ids`**: List of specific image IDs to analyze
- **`max_images_per_row`**: Layout control for comparison views
- **`images_per_group`**: Grouping for invalid annotation analysis

## 📊 Analysis & Visualization

### 1. Metrics Visualization
- **Point Reduction Analysis**: Distribution of point count changes
- **IoU Metrics**: Intersection over Union scores for quality assessment
- **Processing Statistics**: Summary of cleaning operations and results

### 2. Comparison Visualization
- **Side-by-side Views**: Original vs. cleaned annotation comparison
- **Change Highlighting**: Visual indication of polygon modifications
- **Quality Assessment**: Before/after analysis of annotation quality

### 3. Problem Case Analysis
- **Invalid Annotations**: Identification and visualization of failed cases
- **Error Reports**: Detailed analysis of processing failures
- **Extreme Cases**: Special case analysis for edge conditions

### 4. Quality Control Reports
- **Processing Metrics**: Comprehensive statistics on cleaning operations
- **Error Logging**: Detailed tracking of issues and resolutions
- **Recommendation Engine**: Suggestions for parameter tuning

## 🔍 Advanced Features

### Multi-segment Polygon Connection
- **Thin Line Trick**: Connects fragmented polygon segments
- **Distance-based Linking**: Intelligent connection of nearby segments
- **Contour Optimization**: Maintains polygon integrity during connection

### RLE to Polygon Conversion
- **Format Flexibility**: Handles both RLE and polygon input formats
- **Contour Extraction**: Converts RLE masks to polygon contours
- **Quality Preservation**: Maintains annotation accuracy during conversion

### Memory and Performance Optimization
- **Batch Processing**: Efficient handling of large datasets
- **Memory Management**: Optimized for large annotation files
- **Progress Tracking**: Real-time progress monitoring with tqdm

## 📈 Best Practices

### Parameter Tuning
1. **Start Conservative**: Begin with default parameters
2. **Test Small**: Validate on subset before full dataset processing
3. **Monitor Quality**: Use visualization tools to assess results
4. **Iterate**: Gradually adjust parameters based on results

### Quality Control
1. **Review Visualizations**: Carefully examine comparison views
2. **Check Metrics**: Monitor IoU scores and point reduction
3. **Validate Output**: Verify cleaned annotations meet requirements
4. **Document Settings**: Record successful parameter combinations

### Performance Optimization
1. **Batch Size**: Adjust based on available memory
2. **Parameter Balance**: Find optimal balance between quality and speed
3. **Intermediate Saves**: Save progress for long processing jobs
4. **Resource Monitoring**: Monitor memory usage during processing

## 🛠️ Requirements & Dependencies

### Core Dependencies
- **Python 3.6+**
- **OpenCV** (`cv2`) - Image processing and contour operations
- **NumPy** - Numerical operations and array handling
- **PyCocoTools** - COCO format parsing and manipulation
- **Shapely** - Geometric operations and validation
- **Matplotlib** - Visualization and plotting
- **tqdm** - Progress tracking

### Optional Dependencies
- **IPyWidgets** - Enhanced Jupyter interactivity
- **Jupyter** - Notebook environment (for interactive use)

## 🔗 Integration & Workflow

### Typical Workflow
1. **Data Preparation**: Organize COCO annotations and images
2. **Initial Analysis**: Run notebook to assess current annotation quality
3. **Parameter Tuning**: Adjust cleaning parameters based on results
4. **Full Processing**: Process entire dataset with optimized settings
5. **Quality Review**: Validate results through visualization and metrics
6. **Export & Archive**: Save cleaned annotations and processing reports

### Integration with Other Tools
- **Class Aggregation**: Combine with `src/experiments/coco.py` for class remapping
- **Validation Pipelines**: Use cleaned annotations in training workflows
- **Quality Assessment**: Integrate metrics into annotation quality monitoring

## 📝 Output Files

### Primary Outputs
- **Cleaned Annotations**: COCO format JSON with optimized polygons
- **Processing Metrics**: Comprehensive statistics and analysis
- **Visualization Plots**: PNG files for quality assessment

### Optional Outputs
- **Invalid Annotation Reports**: Detailed analysis of failed cases
- **Extreme Cases Analysis**: Special case documentation
- **Processing Logs**: Complete operation history and error tracking
  
  Naming note:
  - `output/annotations_polytool.json`: Default cleaned output path used by the notebook

## 🚨 Troubleshooting

### Common Issues
- **Memory Errors**: Reduce batch size or use smaller dataset subsets
- **Visualization Problems**: Check image paths and format compatibility
- **Poor Cleaning Results**: Adjust simplification and area thresholds
- **Processing Failures**: Review error logs and validate input data

### Debugging Tips
- **Start Small**: Test with minimal dataset first
- **Check Logs**: Review error messages and processing output
- **Validate Input**: Ensure COCO format compliance
- **Monitor Resources**: Track memory and CPU usage

## 📚 Additional Resources

### Related Files
- **`Cleanup Annot.ipynb`**: Alternative cleanup approach
- **`polygon_cleanup.py.bak`**: Previous version reference
- **`problematic_cases_analysis.py`**: Additional analysis tools
- **`fix_failed_rle_annotations.py`**: RLE-specific repair utilities
  
  Removed/merged:
  - `visualization.ipynb` (visualization features are now in `polygon_cleanup.ipynb`)

### Documentation
- **Inline Comments**: Comprehensive code documentation
- **Example Usage**: Working examples in notebook cells
- **Parameter Guides**: Detailed explanation of all options
- **Best Practices**: Proven approaches for optimal results

---

*This toolkit provides a comprehensive solution for COCO annotation cleanup, combining interactive analysis with robust processing capabilities. The notebook-based approach enables iterative refinement while the standalone module supports automated workflows.* 