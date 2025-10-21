import os
import json
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from shapely.geometry import Polygon
from copy import deepcopy
import random
from matplotlib.gridspec import GridSpec

class COCOAnnotationCleaner:
    def __init__(self, 
                 coco_json_path,
                 images_dir,
                 min_polygon_area=100, 
                 max_hole_area=50, 
                 kernel_size=3,
                 simplification_factor=0.005):
        """
        Initialize COCO annotation cleaner
        
        Parameters:
        - coco_json_path: Path to COCO JSON file
        - images_dir: Directory containing the images
        - min_polygon_area: Minimum area for a polygon to be kept
        - max_hole_area: Maximum area for a hole to be filled
        - kernel_size: Size of kernel for morphological operations
        - simplification_factor: Higher values create more simplified polygons
        """
        self.coco_json_path = coco_json_path
        self.images_dir = images_dir
        self.min_polygon_area = min_polygon_area
        self.max_hole_area = max_hole_area
        self.kernel_size = kernel_size
        self.simplification_factor = simplification_factor
        
        # Load COCO dataset
        self.coco = COCO(coco_json_path)
        self.data = json.load(open(coco_json_path))
        
        # Initialize metrics storage
        self.metrics = {
            'annotation_id': [],
            'original_points': [],
            'simplified_points': [],
            'point_reduction_percent': [],
            'iou': []
        }
        
    def clean_annotations(self, mask, min_polygon_area=None, max_hole_area=None, simplification_factor=None):
        """
        Clean annotation masks by:
        1. Ensuring polygons are properly closed
        2. Smoothing polygon boundaries
        3. Filling small holes
        4. Removing tiny isolated mask regions
        5. Applying more aggressive polygon simplification
        
        Parameters:
        - mask: Binary mask (numpy array where 1 is the annotation, 0 is background)
        - min_polygon_area: Minimum area for a polygon to be kept
        - max_hole_area: Maximum area for a hole to be filled
        - simplification_factor: Douglas-Peucker algorithm parameter (higher = more simplified)
        
        Returns:
        - Cleaned binary mask
        """
        if min_polygon_area is None:
            min_polygon_area = self.min_polygon_area
        if max_hole_area is None:
            max_hole_area = self.max_hole_area
        if simplification_factor is None:
            simplification_factor = self.simplification_factor
            
        # Convert mask to proper format for cv2
        mask_uint8 = (mask * 255).astype(np.uint8)
        
        # Find contours in the mask - using RETR_EXTERNAL to only get outer contours first
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create a blank mask for the clean result
        clean_mask = np.zeros_like(mask_uint8)
        
        # Process each contour (outer boundaries)
        for contour in contours:
            # Calculate contour area
            area = cv2.contourArea(contour)
            
            # Skip tiny isolated regions (droplets)
            if area < min_polygon_area:
                continue
            
            # Ensure contour is closed
            if not cv2.isContourConvex(contour):
                # Get the convex hull to ensure a closed shape
                hull = cv2.convexHull(contour)
                
                # Check if the hull is significantly different from the original
                hull_area = cv2.contourArea(hull)
                if hull_area > area * 1.5:  # If hull is much larger, the shape might be too complex
                    # Try to simplify the contour first
                    epsilon = 0.01 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    
                    # If the simplified contour is still not convex, use the hull
                    if not cv2.isContourConvex(approx):
                        contour = hull
                    else:
                        contour = approx
                else:
                    contour = hull
            
            # More aggressive polygon simplification using Douglas-Peucker algorithm
            epsilon = simplification_factor * cv2.arcLength(contour, True)
            approx_contour = cv2.approxPolyDP(contour, epsilon, True)
            
            # Draw the simplified contour (filled)
            cv2.drawContours(clean_mask, [approx_contour], 0, 255, -1)
        
        # Now handle holes (if any) with RETR_CCOMP
        contours, hierarchy = cv2.findContours(clean_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0 and hierarchy is not None:
            # Create a copy of the current mask for hole filling
            hole_filled_mask = clean_mask.copy()
            
            for i, contour in enumerate(contours):
                # Check if this is a hole (inner contour)
                if hierarchy[0][i][3] >= 0:  # Has parent, so it's a hole
                    area = cv2.contourArea(contour)
                    if area < max_hole_area:
                        # Fill small holes
                        cv2.drawContours(hole_filled_mask, [contour], 0, 255, -1)
            
            clean_mask = hole_filled_mask
        
        # Convert back to original format
        clean_mask_bin = clean_mask / 255
        return clean_mask_bin
    
    def clean_annotations_morphology(self, mask):
        """
        Clean annotation masks using morphological operations
        
        Parameters:
        - mask: Binary mask (numpy array where 1 is the annotation, 0 is background)
        
        Returns:
        - Cleaned binary mask
        """
        # Convert mask to proper format for cv2
        mask_uint8 = (mask * 255).astype(np.uint8)
        
        # Create kernel
        kernel = np.ones((self.kernel_size, self.kernel_size), np.uint8)
        
        # Opening operation to remove small objects (droplets)
        opening = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel)
        
        # Closing operation to fill small holes
        closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel)
        
        # Convert back to original format
        clean_mask_bin = closing / 255
        return clean_mask_bin
    
    def polygon_to_mask(self, polygon, img_shape):
        """Convert polygon to binary mask."""
        mask = np.zeros(img_shape, dtype=np.uint8)
        polygon = np.array(polygon, dtype=np.int32).reshape((-1, 2))
        cv2.fillPoly(mask, [polygon], 1)
        return mask
    
    def mask_to_polygon(self, mask, simplification_factor=None):
        """
        Convert binary mask to simplified polygon.
        
        Parameters:
        - mask: Binary mask
        - simplification_factor: Higher values create more simplified polygons
        
        Returns:
        - Polygon coordinates in COCO format [x1, y1, x2, y2, ...]
        """
        if simplification_factor is None:
            simplification_factor = self.simplification_factor
            
        # Find contours in the mask
        contours, _ = cv2.findContours(
            (mask * 255).astype(np.uint8),
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # If no contours found, return empty polygon
        if not contours:
            return []
        
        # Get the largest contour
        cnt = max(contours, key=cv2.contourArea)
        
        # Apply Douglas-Peucker algorithm for polygon simplification
        epsilon = simplification_factor * cv2.arcLength(cnt, True)
        approx_cnt = cv2.approxPolyDP(cnt, epsilon, True)
        
        # Flatten the contour to a list [x1, y1, x2, y2, ...]
        polygon = approx_cnt.flatten().tolist()
        
        return polygon
    
    def calculate_iou(self, mask1, mask2):
        """Calculate IoU between two binary masks."""
        intersection = np.logical_and(mask1, mask2).sum()
        union = np.logical_or(mask1, mask2).sum()
        if union == 0:
            return 0
        return intersection / union
    
    def simplify_dataset(self, output_json_path, use_morphology=False, simplification_factor=None):
        """
        Process the entire dataset and save as a new COCO JSON file
        
        Parameters:
        - output_json_path: Path to save the cleaned COCO JSON
        - use_morphology: If True, use morphological operations instead of contour-based cleaning
        - simplification_factor: Override default simplification factor
        
        Returns:
        - Metrics dictionary
        """
        if simplification_factor is None:
            simplification_factor = self.simplification_factor
            
        new_data = deepcopy(self.data)
        new_anns = []
        
        # Process each annotation
        for ann in tqdm(self.data['annotations'], desc="Processing annotations"):
            # Get image info
            img_info = self.coco.loadImgs(ann['image_id'])[0]
            img_shape = (img_info['height'], img_info['width'])
            
            # Process segmentation based on type
            if type(ann['segmentation']) == list:
                # Polygon format
                # For this example, we'll just process the first polygon if there are multiple
                polygon = ann['segmentation'][0]
                original_points = len(polygon) // 2
                
                # Convert polygon to mask
                mask = self.polygon_to_mask(
                    np.array(polygon).reshape(-1, 2),
                    img_shape
                )
                
                # Clean the mask
                if use_morphology:
                    clean_mask = self.clean_annotations_morphology(mask)
                else:
                    clean_mask = self.clean_annotations(mask, simplification_factor=simplification_factor)
                
                # Convert mask back to polygon
                clean_polygon = self.mask_to_polygon(clean_mask, simplification_factor=simplification_factor)
                
                # Skip if the cleaned mask has no valid polygon
                if not clean_polygon:
                    continue
                
                # Calculate metrics
                simplified_points = len(clean_polygon) // 2
                point_reduction = (original_points - simplified_points) / original_points * 100 if original_points > 0 else 0
                iou = self.calculate_iou(mask, clean_mask)
                
                # Update metrics
                self.metrics['annotation_id'].append(ann['id'])
                self.metrics['original_points'].append(original_points)
                self.metrics['simplified_points'].append(simplified_points)
                self.metrics['point_reduction_percent'].append(point_reduction)
                self.metrics['iou'].append(iou)
                
                # Update annotation with cleaned polygon
                new_ann = deepcopy(ann)
                new_ann['segmentation'] = [clean_polygon]
                new_anns.append(new_ann)
            else:
                # RLE format - need to handle different formats
                try:
                    # Try direct decoding first
                    mask = mask_util.decode(ann['segmentation'])
                except Exception as e:
                    # If that fails, try to handle different RLE formats
                    if isinstance(ann['segmentation'], dict) and 'counts' in ann['segmentation'] and 'size' in ann['segmentation']:
                        # Get size from the dict
                        h, w = ann['segmentation']['size']
                        
                        # Handle different types of 'counts'
                        if isinstance(ann['segmentation']['counts'], list):
                            # If counts is a list, convert to proper RLE format
                            rle = {
                                'counts': ann['segmentation']['counts'],
                                'size': [h, w]
                            }
                            mask = np.zeros((h, w), dtype=np.uint8)
                            
                            # Try decoding with pycocotools
                            try:
                                mask = mask_util.decode(rle)
                            except Exception:
                                # Fallback: manually reconstruct mask from RLE counts
                                flat_mask = np.zeros(h * w, dtype=np.uint8)
                                idx = 0
                                val = 0
                                for count in rle['counts']:
                                    if idx + count > h * w:
                                        count = h * w - idx
                                    flat_mask[idx:idx+count] = val
                                    idx += count
                                    val = 1 - val  # Toggle between 0 and 1
                                
                                mask = flat_mask.reshape(h, w)
                        else:
                            # Handle string format counts
                            counts = ann['segmentation']['counts']
                            if isinstance(counts, bytes):
                                counts = counts.decode('utf-8')
                            
                            rle = {
                                'counts': counts,
                                'size': [h, w]
                            }
                            mask = mask_util.decode(rle)
                    else:
                        # If we can't decode the RLE in any recognized format, skip this annotation
                        print(f"Warning: Could not decode RLE format for annotation {ann['id']}. Skipping.")
                        continue
                
                # Count number of boundary points (approximation)
                original_contours, _ = cv2.findContours(
                    (mask * 255).astype(np.uint8),
                    cv2.RETR_EXTERNAL, 
                    cv2.CHAIN_APPROX_SIMPLE
                )
                original_points = sum(len(c) for c in original_contours)
                
                # Clean the mask
                if use_morphology:
                    clean_mask = self.clean_annotations_morphology(mask)
                else:
                    clean_mask = self.clean_annotations(mask, simplification_factor=simplification_factor)
                
                clean_contours, _ = cv2.findContours(
                    (clean_mask * 255).astype(np.uint8),
                    cv2.RETR_EXTERNAL, 
                    cv2.CHAIN_APPROX_SIMPLE
                )
                simplified_points = sum(len(c) for c in clean_contours)
                
                # Calculate metrics
                point_reduction = (original_points - simplified_points) / original_points * 100 if original_points > 0 else 0
                iou = self.calculate_iou(mask, clean_mask)
                
                # Update metrics
                self.metrics['annotation_id'].append(ann['id'])
                self.metrics['original_points'].append(original_points)
                self.metrics['simplified_points'].append(simplified_points)
                self.metrics['point_reduction_percent'].append(point_reduction)
                self.metrics['iou'].append(iou)
                
                # Convert back to RLE, preserving the original format
                clean_mask_uint8 = (clean_mask * 255).astype(np.uint8)
                
                # Use the same format as the original
                if isinstance(ann['segmentation'], dict) and 'counts' in ann['segmentation'] and 'size' in ann['segmentation']:
                    # If original was a dict with counts and size
                    clean_rle = mask_util.encode(np.asfortranarray(clean_mask_uint8))
                    
                    if isinstance(ann['segmentation']['counts'], list):
                        # Try to maintain the list format for counts
                        try:
                            # Convert RLE to same format as input
                            h, w = ann['segmentation']['size']
                            counts_list = mask_util.frPyObjects(clean_rle, h, w)['counts']
                            if isinstance(counts_list, bytes):
                                # Convert compressed RLE to list if needed
                                flat_mask = mask_util.decode(clean_rle).flatten()
                                counts_list = []
                                current_val = 0  # RLE starts with background (0)
                                count = 0
                                
                                for pixel in flat_mask:
                                    if pixel == current_val:
                                        count += 1
                                    else:
                                        counts_list.append(count)
                                        current_val = pixel
                                        count = 1
                                
                                # Add the last count
                                if count > 0:
                                    counts_list.append(count)
                            
                            new_segmentation = {
                                'counts': counts_list,
                                'size': ann['segmentation']['size']
                            }
                        except Exception:
                            # Fallback to standard RLE format
                            new_segmentation = clean_rle
                            if isinstance(new_segmentation['counts'], bytes):
                                new_segmentation['counts'] = new_segmentation['counts'].decode('utf-8')
                    else:
                        # String format counts
                        new_segmentation = clean_rle
                        if isinstance(new_segmentation['counts'], bytes):
                            new_segmentation['counts'] = new_segmentation['counts'].decode('utf-8')
                else:
                    # Standard RLE format
                    new_segmentation = mask_util.encode(np.asfortranarray(clean_mask_uint8))
                    if isinstance(new_segmentation['counts'], bytes):
                        new_segmentation['counts'] = new_segmentation['counts'].decode('utf-8')
                
                # Update annotation with cleaned RLE
                new_ann = deepcopy(ann)
                new_ann['segmentation'] = new_segmentation
                new_anns.append(new_ann)
        
        # Replace annotations in the new data
        new_data['annotations'] = new_anns
        
        # Save new COCO JSON file
        with open(output_json_path, 'w') as f:
            json.dump(new_data, f)
        
        print(f"Processed dataset saved to {output_json_path}")
        print(f"Average IoU: {np.mean(self.metrics['iou']):.4f}")
        print(f"Average point reduction: {np.mean(self.metrics['point_reduction_percent']):.2f}%")
        
        return self.metrics
    
    def plot_metrics(self, figsize=(15, 10)):
        """Plot metrics comparing original and cleaned annotations."""
        if not self.metrics['annotation_id']:
            print("No metrics available. Run simplify_dataset first.")
            return
            
        fig, axs = plt.subplots(2, 2, figsize=figsize)
        
        # Plot point reduction percentage
        axs[0, 0].hist(self.metrics['point_reduction_percent'], bins=20)
        axs[0, 0].set_title('Point Reduction Percentage')
        axs[0, 0].set_xlabel('Reduction %')
        axs[0, 0].set_ylabel('Count')
        
        # Plot IoU
        axs[0, 1].hist(self.metrics['iou'], bins=20)
        axs[0, 1].set_title('Intersection over Union (IoU)')
        axs[0, 1].set_xlabel('IoU')
        axs[0, 1].set_ylabel('Count')
        
        # Scatter plot of original vs simplified points
        axs[1, 0].scatter(self.metrics['original_points'], self.metrics['simplified_points'], alpha=0.5)
        axs[1, 0].set_title('Original vs Simplified Points')
        axs[1, 0].set_xlabel('Original Points')
        axs[1, 0].set_ylabel('Simplified Points')
        
        # Add y=x line for reference
        max_val = max(max(self.metrics['original_points']), max(self.metrics['simplified_points']))
        axs[1, 0].plot([0, max_val], [0, max_val], 'r--', alpha=0.7)
        
        # Plot IoU vs point reduction
        axs[1, 1].scatter(self.metrics['point_reduction_percent'], self.metrics['iou'], alpha=0.5)
        axs[1, 1].set_title('IoU vs Point Reduction')
        axs[1, 1].set_xlabel('Point Reduction %')
        axs[1, 1].set_ylabel('IoU')
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print(f"Total annotations processed: {len(self.metrics['annotation_id'])}")
        print(f"Average point reduction: {np.mean(self.metrics['point_reduction_percent']):.2f}%")
        print(f"Average IoU: {np.mean(self.metrics['iou']):.4f}")
        print(f"Total points before: {sum(self.metrics['original_points'])}")
        print(f"Total points after: {sum(self.metrics['simplified_points'])}")
        print(f"Overall point reduction: {(1 - sum(self.metrics['simplified_points'])/sum(self.metrics['original_points'])) * 100:.2f}%")

# Standalone visualization function
def visualize_coco_comparison(original_json_path, cleaned_json_path, images_dir, num_samples=10, 
                              random_seed=42, figsize=(15, 8)):
    """
    Visualize side-by-side comparison of original and cleaned annotations from two COCO JSON files
    
    Parameters:
    - original_json_path: Path to the original COCO JSON file
    - cleaned_json_path: Path to the cleaned/simplified COCO JSON file
    - images_dir: Directory containing the images
    - num_samples: Number of random samples to visualize
    - random_seed: Random seed for reproducibility
    - figsize: Size of the figure
    
    Returns:
    - None (displays visualizations)
    """
    # Set random seed for reproducibility
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    # Load both COCO datasets
    original_coco = COCO(original_json_path)
    cleaned_coco = COCO(cleaned_json_path)
    
    # Get all image IDs that exist in both datasets
    original_img_ids = set(original_coco.getImgIds())
    cleaned_img_ids = set(cleaned_coco.getImgIds())
    common_img_ids = list(original_img_ids.intersection(cleaned_img_ids))
    
    if len(common_img_ids) == 0:
        print("No common images found between the two datasets!")
        return
    
    # Select random images to visualize
    num_to_sample = min(num_samples, len(common_img_ids))
    sampled_img_ids = random.sample(common_img_ids, num_to_sample)
    
    # Helper function to draw annotations on an axis
    def draw_annotations(ax, img, coco, anns, title):
        ax.imshow(img)
        
        # Use a fixed color seed for consistent colors between original and cleaned
        color_seed = np.random.RandomState(42)
        
        for ann in anns:
            mask = coco.annToMask(ann)
            
            # Create a consistent color for this instance based on annotation ID
            color_seed.seed(ann['id'])
            color = color_seed.random(3)
            
            # Draw the mask with transparency
            masked_img = np.ma.masked_where(mask==0, mask)
            ax.imshow(masked_img, alpha=0.4, cmap=plt.cm.jet)
            
            # Draw polygon outline
            if isinstance(ann['segmentation'], list):
                for seg in ann['segmentation']:
                    poly = np.array(seg).reshape((-1, 2))
                    ax.plot(poly[:, 0], poly[:, 1], '-', color=color, linewidth=1.5)
            else:
                # For RLE format, draw the contour of the mask
                contours, _ = cv2.findContours(
                    (mask * 255).astype(np.uint8),
                    cv2.RETR_EXTERNAL, 
                    cv2.CHAIN_APPROX_SIMPLE
                )
                for contour in contours:
                    contour = contour.reshape(-1, 2)
                    ax.plot(contour[:, 0], contour[:, 1], '-', color=color, linewidth=1.5)
        
        ax.set_title(title)
        ax.axis("off")
    
    # Function to count polygon points in an annotation
    def count_points_in_ann(ann):
        if isinstance(ann['segmentation'], list):
            return sum(len(seg) // 2 for seg in ann['segmentation'])
        elif isinstance(ann['segmentation'], dict) and 'counts' in ann['segmentation']:
            # For RLE, we estimate complexity by counting contour points
            try:
                mask = original_coco.annToMask(ann) if 'id' in ann else cleaned_coco.annToMask(ann)
                contours, _ = cv2.findContours(
                    (mask * 255).astype(np.uint8),
                    cv2.RETR_EXTERNAL, 
                    cv2.CHAIN_APPROX_SIMPLE
                )
                return sum(len(contour) for contour in contours)
            except:
                return 0
        return 0
    
    # Process each sampled image
    for i, img_id in enumerate(sampled_img_ids):
        print(f"Processing image {i+1}/{num_to_sample} (ID: {img_id})")
        
        # Get image info
        img_info = original_coco.loadImgs(ids=[img_id])[0]
        img_path = os.path.join(images_dir, img_info['file_name'])
        
        try:
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Could not read image {img_path}")
                continue
                
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Get annotations for this image from both datasets
            original_ann_ids = original_coco.getAnnIds(imgIds=img_id)
            cleaned_ann_ids = cleaned_coco.getAnnIds(imgIds=img_id)
            
            original_anns = original_coco.loadAnns(original_ann_ids)
            cleaned_anns = cleaned_coco.loadAnns(cleaned_ann_ids)
            
            if not original_anns or not cleaned_anns:
                print(f"Warning: No annotations found for image ID {img_id}")
                continue
            
            # Sort annotations by ID for a more direct comparison
            original_anns.sort(key=lambda x: x['id'])
            cleaned_anns.sort(key=lambda x: x['id'])
                
            # Create figure with 2 columns: original and cleaned
            fig = plt.figure(figsize=figsize)
            gs = GridSpec(1, 2, figure=fig, width_ratios=[1, 1])
            
            ax1 = fig.add_subplot(gs[0, 0])
            ax2 = fig.add_subplot(gs[0, 1])
            
            # Draw original annotations
            draw_annotations(ax1, img, original_coco, original_anns, 
                             f"Original ({len(original_anns)} annotations)")
            
            # Draw cleaned annotations
            draw_annotations(ax2, img, cleaned_coco, cleaned_anns, 
                             f"Cleaned ({len(cleaned_anns)} annotations)")
            
            # Calculate points for this image
            original_points = sum(count_points_in_ann(ann) for ann in original_anns)
            cleaned_points = sum(count_points_in_ann(ann) for ann in cleaned_anns)
            
            # Calculate point reduction percentage
            if original_points > 0:
                reduction = (original_points - cleaned_points) / original_points * 100
            else:
                reduction = 0
                
            # Debug print for this image
            print(f"  Image {img_info['file_name']}: Original points: {original_points}, Cleaned points: {cleaned_points}")
            print(f"  Reduction: {reduction:.1f}%")
            
            # Add a suptitle with metrics
            fig.suptitle(f"Image: {img_info['file_name']} | Points: {original_points} → {cleaned_points} | Reduction: {reduction:.1f}%", 
                         fontsize=14)
            
            plt.tight_layout()
            plt.subplots_adjust(top=0.9)  # Make room for the suptitle
            plt.show()
            
        except Exception as e:
            print(f"Error visualizing image ID {img_id}: {str(e)}")
            continue
    
    # Show overall statistics
    print("\nOverall Statistics:")
    
    # Calculate total points for all annotations in both datasets
    original_points_total = 0
    cleaned_points_total = 0
    
    # Process original annotations
    for ann in original_coco.loadAnns(original_coco.getAnnIds()):
        original_points_total += count_points_in_ann(ann)
    
    # Process cleaned annotations
    for ann in cleaned_coco.loadAnns(cleaned_coco.getAnnIds()):
        cleaned_points_total += count_points_in_ann(ann)
    
    # Calculate total annotation counts
    original_total = len(original_coco.getAnnIds())
    cleaned_total = len(cleaned_coco.getAnnIds())
    
    print(f"Total annotations: Original: {original_total}, Cleaned: {cleaned_total}")
    
    # Calculate point reduction percentage
    if original_points_total > 0:
        point_reduction = (original_points_total - cleaned_points_total) / original_points_total * 100
        print(f"Total points: Original: {original_points_total}, Cleaned: {cleaned_points_total}")
        print(f"Point reduction: {point_reduction:.2f}%")
    else:
        print("No points found in original dataset to calculate reduction percentage.") 