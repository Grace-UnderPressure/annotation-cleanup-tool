import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from typing import Dict, List, Any

def analyze_problematic_cases(metrics: Dict[str, Any], threshold_iou: float = 0.8) -> Dict[str, List[int]]:
    """
    Analyze and categorize problematic cases from the metrics.
    
    Parameters:
    - metrics: Dictionary containing processing metrics from PolygonAnnotationCleaner
    - threshold_iou: IoU threshold for considering a case problematic (default: 0.8)
    
    Returns:
    - Dictionary containing problematic cases by category:
        - negative_reduction: Cases where point count increased
        - low_iou: Cases with IoU below threshold
        - invalid: Cases with invalid annotations
    """
    problematic_cases = {
        'negative_reduction': [],
        'low_iou': [],
        'invalid': []
    }
    
    # Analyze point reductions and IoU scores
    for i, (reduction, iou) in enumerate(zip(metrics['point_reductions'], metrics['iou_scores'])):
        if reduction < 0:
            problematic_cases['negative_reduction'].append(i)
        if iou < threshold_iou:
            problematic_cases['low_iou'].append(i)
    
    # Add invalid annotations
    problematic_cases['invalid'] = metrics['invalid_ann_ids']
    
    return problematic_cases

def visualize_problematic_cases(cleaner, problematic_cases: Dict[str, List[int]], 
                              original_json_path: str, cleaned_json_path: str, 
                              image_dir: str, save_dir: str = None) -> None:
    """
    Visualize problematic cases with clear problem indicators.
    
    Parameters:
    - cleaner: PolygonAnnotationCleaner instance
    - problematic_cases: Dictionary of problematic cases by category
    - original_json_path: Path to original COCO JSON
    - cleaned_json_path: Path to cleaned COCO JSON
    - image_dir: Directory containing images
    - save_dir: Directory to save visualizations (optional)
    """
    # Load COCO datasets
    original_coco = COCO(original_json_path)
    cleaned_coco = COCO(cleaned_json_path)
    
    # Create save directory if specified
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    # Process each category of problematic cases
    for category, cases in problematic_cases.items():
        if not cases:
            print(f"No {category} cases found.")
            continue
            
        print(f"\nVisualizing {category} cases...")
        
        # Create figure for this category
        fig = plt.figure(figsize=(15, 5 * len(cases)))
        
        for idx, case_id in enumerate(cases):
            try:
                # Get annotation and image info
                ann = original_coco.loadAnns(case_id)[0]
                img_id = ann['image_id']
                img_info = original_coco.loadImgs(img_id)[0]
                
                # Read image
                img_path = os.path.join(image_dir, img_info['file_name'])
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Create subplot
                ax = plt.subplot(len(cases), 1, idx + 1)
                
                # Draw original and cleaned annotations
                original_anns = original_coco.loadAnns([case_id])
                cleaned_anns = cleaned_coco.loadAnns([case_id])
                
                # Draw annotations
                cleaner.draw_annotations(ax, img, original_coco, original_anns, 
                                       f"{category.upper()} - ID: {case_id}")
                
                # Add problem indicators
                if category == 'negative_reduction':
                    reduction = cleaner.metrics['point_reductions'][case_id]
                    ax.text(0.02, 0.98, f"Point Reduction: {reduction:.2f}%",
                           transform=ax.transAxes, fontsize=10,
                           bbox=dict(facecolor='red', alpha=0.5))
                elif category == 'low_iou':
                    iou = cleaner.metrics['iou_scores'][case_id]
                    ax.text(0.02, 0.98, f"IoU Score: {iou:.4f}",
                           transform=ax.transAxes, fontsize=10,
                           bbox=dict(facecolor='orange', alpha=0.5))
                elif category == 'invalid':
                    reason = cleaner.metrics['invalid_ann_reasons'].get(case_id, 'Unknown reason')
                    ax.text(0.02, 0.98, f"Invalid Reason: {reason}",
                           transform=ax.transAxes, fontsize=10,
                           bbox=dict(facecolor='red', alpha=0.5))
                
                # Add comparison metrics
                if category in ['negative_reduction', 'low_iou']:
                    orig_points = len(original_anns[0]['segmentation'][0]) // 2
                    clean_points = len(cleaned_anns[0]['segmentation'][0]) // 2
                    ax.text(0.02, 0.90, f"Points: {orig_points} → {clean_points}",
                           transform=ax.transAxes, fontsize=10,
                           bbox=dict(facecolor='white', alpha=0.7))
                
            except Exception as e:
                print(f"Error processing case {case_id}: {str(e)}")
                continue
        
        plt.tight_layout()
        
        # Save figure if save_dir is specified
        if save_dir:
            save_path = os.path.join(save_dir, f"{category}_cases.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved {category} cases visualization to {save_path}")
        
        plt.show()
        plt.close()

def generate_problematic_cases_report(problematic_cases: Dict[str, List[int]], 
                                    metrics: Dict[str, Any], 
                                    save_path: str = None) -> None:
    """
    Generate a detailed report of problematic cases.
    
    Parameters:
    - problematic_cases: Dictionary of problematic cases by category
    - metrics: Dictionary containing processing metrics from PolygonAnnotationCleaner
    - save_path: Path to save the report (optional)
    """
    report = []
    report.append("Problematic Cases Analysis Report")
    report.append("=" * 50 + "\n")
    
    # Summary statistics
    report.append("Summary Statistics:")
    report.append(f"Total Negative Reduction Cases: {len(problematic_cases['negative_reduction'])}")
    report.append(f"Total Low IoU Cases: {len(problematic_cases['low_iou'])}")
    report.append(f"Total Invalid Annotations: {len(problematic_cases['invalid'])}\n")
    
    # Detailed analysis for each category
    for category, cases in problematic_cases.items():
        if not cases:
            continue
            
        report.append(f"\n{category.upper()} CASES ANALYSIS")
        report.append("-" * 30)
        
        for case_id in cases:
            report.append(f"\nCase ID: {case_id}")
            
            if category == 'negative_reduction':
                reduction = metrics['point_reductions'][case_id]
                iou = metrics['iou_scores'][case_id]
                report.append(f"Point Reduction: {reduction:.2f}%")
                report.append(f"IoU Score: {iou:.4f}")
                
            elif category == 'low_iou':
                iou = metrics['iou_scores'][case_id]
                reduction = metrics['point_reductions'][case_id]
                report.append(f"IoU Score: {iou:.4f}")
                report.append(f"Point Reduction: {reduction:.2f}%")
                
            elif category == 'invalid':
                reason = metrics['invalid_ann_reasons'].get(case_id, 'Unknown reason')
                report.append(f"Invalid Reason: {reason}")
    
    # Add recommendations
    report.append("\nRECOMMENDATIONS")
    report.append("-" * 30)
    report.append("1. Review cases with negative point reduction")
    report.append("2. Adjust simplification parameters for low IoU cases")
    report.append("3. Manually fix invalid annotations")
    report.append("4. Consider adding more validation steps")
    
    # Save report if save_path is specified
    if save_path:
        with open(save_path, 'w') as f:
            f.write('\n'.join(report))
        print(f"Saved report to {save_path}")
    
    # Print report
    print('\n'.join(report)) 