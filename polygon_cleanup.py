import os
import json
import numpy as np
import cv2
import matplotlib
# Check runtime environment and set appropriate backend
import sys
if 'ipykernel' in sys.modules:
    # Jupyter notebook environment
    matplotlib.use('inline')
elif os.environ.get('WSL_DISTRO_NAME'):
    matplotlib.use('TkAgg')  # Use TkAgg backend in WSL
else:
    matplotlib.use('Agg')  # Use Agg backend in other environments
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

class PolygonAnnotationCleaner:
    """
    Enhanced COCO annotation cleaner with focus on proper polygon cleanup.
    Ensures all polygons are closed before processing and maintains polygon integrity.
    """
    
    def __init__(self, 
                 coco_json_path,
                 images_dir,
                 min_polygon_area=100, 
                 max_hole_area=50, 
                 kernel_size=3,
                 simplification_factor=0.005):
        """
        Initialize polygon annotation cleaner
        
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
            'total_annotations': 0,
            'cleaned_annotations': 0,
            'invalid_annotations': 0,
            'point_reduction': 0.0,
            'iou_scores': [],
            'original_points': [],
            'cleaned_points': [],
            'point_reductions': [],
            'invalid_ann_ids': [],
            'invalid_ann_reasons': {}
        }
    
    def ensure_closed_polygon(self, polygon):
        """
        Ensures a polygon is closed (first and last points are the same)
        
        Parameters:
        - polygon: Polygon coordinates in COCO format [x1, y1, x2, y2, ...]
        
        Returns:
        - Closed polygon coordinates
        """
        # If polygon is empty, return as is
        if not polygon or len(polygon) < 4:
            return polygon
        
        # Reshape to coordinates
        points = np.array(polygon).reshape(-1, 2)
        
        # Check if the polygon is already closed
        if len(points) > 1 and np.array_equal(points[0], points[-1]):
            return polygon
        
        # Close the polygon by adding the first point at the end
        closed_points = np.vstack([points, points[0]])
        closed_polygon = closed_points.flatten().tolist()
        
        # Verify closure was successful
        verify_points = np.array(closed_polygon).reshape(-1, 2)
        if len(verify_points) > 1 and not np.array_equal(verify_points[0], verify_points[-1]):
            print(f"Warning: Failed to close polygon properly!")
            # Force closure
            closed_polygon[-2:] = closed_polygon[:2]
        
        return closed_polygon
    
    def validate_polygon(self, polygon):
        """
        Validates if a polygon is valid and can be processed
        
        Parameters:
        - polygon: Polygon coordinates in COCO format [x1, y1, x2, y2, ...]
        
        Returns:
        - True if valid, False otherwise
        """
        # Check if polygon has enough points
        if not polygon or len(polygon) < 6:  # At least 3 points (6 coordinates)
            return False
        
        # Reshape to coordinates
        try:
            points = np.array(polygon).reshape(-1, 2)
            
            # Check if there are duplicate consecutive points
            for i in range(len(points)-1):
                if np.array_equal(points[i], points[i+1]):
                    return False
            
            # Try to create a Shapely polygon to check validity
            shapely_poly = Polygon(points)
            if not shapely_poly.is_valid:
                return False
                
            # Check area
            if shapely_poly.area < self.min_polygon_area:
                return False
                
            return True
        except:
            return False
    
    def polygon_to_mask(self, polygon, img_shape):
        """
        Convert polygon to binary mask.
        
        Parameters:
        - polygon: Array of polygon coordinates shaped (-1, 2)
        - img_shape: Shape of the output mask (height, width)
        
        Returns:
        - Binary mask
        """
        try:
            # Validate input parameters
            if not isinstance(polygon, np.ndarray):
                polygon = np.array(polygon, dtype=np.int32)
            if polygon.size == 0:
                return np.zeros(img_shape, dtype=np.uint8)
                
            # Ensure polygon is a 2D array
            if len(polygon.shape) != 2 or polygon.shape[1] != 2:
                polygon = polygon.reshape(-1, 2)
                
            # Validate coordinate range
            polygon = np.clip(polygon, 0, [img_shape[1]-1, img_shape[0]-1])
            
            # Create mask
            mask = np.zeros(img_shape, dtype=np.uint8)
            
            # Ensure polygon has at least 3 points
            if len(polygon) >= 3:
                # Ensure polygon is closed
                if not np.array_equal(polygon[0], polygon[-1]):
                    polygon = np.vstack([polygon, polygon[0]])
                
                # Ensure polygon is a contiguous memory block
                polygon = np.ascontiguousarray(polygon)
                
                # Ensure correct data type
                polygon = polygon.astype(np.int32)
                
                # Draw polygon
                cv2.fillPoly(mask, [polygon], 1)
            
            return mask
        except Exception as e:
            print(f"Error in polygon_to_mask: {str(e)}")
            print(f"Polygon shape: {polygon.shape if isinstance(polygon, np.ndarray) else 'not numpy array'}")
            print(f"Polygon dtype: {polygon.dtype if isinstance(polygon, np.ndarray) else 'not numpy array'}")
            return np.zeros(img_shape, dtype=np.uint8)
    
    def mask_to_polygon(self, mask, simplification_factor=None):
        """
        Convert binary mask to simplified polygon.
        
        Parameters:
        - mask: Binary mask
        - simplification_factor: Higher values create more simplified polygons
        
        Returns:
        - Polygon coordinates in COCO format [x1, y1, x2, y2, ...]
        """
        try:
            if simplification_factor is None:
                simplification_factor = self.simplification_factor
                
            # Validate input mask
            if not isinstance(mask, np.ndarray):
                mask = np.array(mask)
            if mask.size == 0:
                return []
                
            # Ensure mask is binary
            mask = (mask > 0).astype(np.uint8) * 255
            
            # Find contours
            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL, 
                cv2.CHAIN_APPROX_SIMPLE
            )
            
            # If no contours found, return empty polygon
            if not contours:
                return []
            
            # Get largest contour
            cnt = max(contours, key=cv2.contourArea)
            
            # Apply Douglas-Peucker algorithm for polygon simplification
            epsilon = simplification_factor * cv2.arcLength(cnt, True)
            approx_cnt = cv2.approxPolyDP(cnt, epsilon, True)
            
            # Ensure polygon has at least 3 points
            if len(approx_cnt) < 3:
                approx_cnt = cnt
            
            # Ensure polygon is closed - convert to COCO format and close
            polygon = approx_cnt.flatten().tolist()
            return self.ensure_closed_polygon(polygon)
        except Exception as e:
            print(f"Error in mask_to_polygon: {str(e)}")
            return []
    
    def connect_multi_segment_polygons(self, polygons):
        """
        Connect multiple polygon segments using thin line trick.
        Based on: https://github.com/ultralytics/JSON2YOLO/blob/89843f9b0b9646164369dacab998b129ad003951/general_json2yolo.py#L332
        
        Args:
            polygons: List of polygon segments [[x1,y1,x2,y2,...], ...]
            
        Returns:
            List of connected polygon segments
        """
        if not polygons or len(polygons) == 1:
            return polygons
            
        # Convert polygons to numpy arrays
        poly_arrays = [np.array(poly).reshape(-1, 2) for poly in polygons]
        
        # Find the closest points between each pair of polygons
        connected_polygons = []
        used_indices = set()
        
        for i in range(len(poly_arrays)):
            if i in used_indices:
                continue
                
            current_poly = poly_arrays[i]
            used_indices.add(i)
            
            # Find the closest polygon to connect
            while True:
                min_dist = float('inf')
                closest_idx = -1
                closest_point1 = None
                closest_point2 = None
                
                for j in range(len(poly_arrays)):
                    if j in used_indices:
                        continue
                        
                    # Find closest points between current polygon and this polygon
                    for p1 in current_poly:
                        for p2 in poly_arrays[j]:
                            dist = np.linalg.norm(p1 - p2)
                            if dist < min_dist:
                                min_dist = dist
                                closest_idx = j
                                closest_point1 = p1
                                closest_point2 = p2
                
                # If no more polygons to connect or distance is too large, break
                if closest_idx == -1 or min_dist > 10:  # Threshold for connection
                    break
                    
                # Connect the polygons with a thin line
                current_poly = np.vstack([
                    current_poly,
                    np.linspace(closest_point1, closest_point2, 2).astype(np.int32),
                    poly_arrays[closest_idx]
                ])
                used_indices.add(closest_idx)
            
            # Add the connected polygon
            connected_polygons.append(current_poly.flatten().tolist())
        
        return connected_polygons

    def clamp_polygon_to_bounds(self, polygon, img_shape):
        """
        Clamp polygon coordinates to image boundaries.
        
        Args:
            polygon: Polygon coordinates [x1,y1,x2,y2,...]
            img_shape: Image shape (height, width)
            
        Returns:
            Clamped polygon coordinates
        """
        if not polygon or len(polygon) < 4:
            return polygon
            
        # Reshape to coordinates
        points = np.array(polygon).reshape(-1, 2)
        
        # Clamp coordinates
        points[:, 0] = np.clip(points[:, 0], 0, img_shape[1] - 1)
        points[:, 1] = np.clip(points[:, 1], 0, img_shape[0] - 1)
        
        return points.flatten().tolist()

    def clean_polygon(self, polygon, img_shape, simplification_factor=None):
        """
        Clean a polygon by converting to mask, cleaning, and converting back to polygon.
        
        Parameters:
        - polygon: Polygon coordinates in COCO format [x1, y1, x2, y2, ...]
        - img_shape: Shape of the image (height, width)
        - simplification_factor: Higher values create more simplified polygons
        
        Returns:
        - Cleaned polygon coordinates
        """
        try:
            # Validate and ensure polygon is closed
            if not self.validate_polygon(polygon):
                return []
                
            # Clamp polygon to image boundaries
            polygon = self.clamp_polygon_to_bounds(polygon, img_shape)
            
            closed_polygon = self.ensure_closed_polygon(polygon)
            
            # Convert to numpy array and ensure correct format
            polygon_array = np.array(closed_polygon, dtype=np.float32).reshape(-1, 2)
            
            # Convert to mask
            mask = self.polygon_to_mask(polygon_array, img_shape)
            
            # Clean mask
            clean_mask = self.clean_mask(mask, simplification_factor)
            
            # Convert back to polygon
            clean_polygon = self.mask_to_polygon(clean_mask, simplification_factor)
            
            # Final validation
            if not self.validate_polygon(clean_polygon):
                # If cleaned polygon is invalid, return original closed polygon
                return closed_polygon
                
            return clean_polygon
        except Exception as e:
            print(f"Error in clean_polygon: {str(e)}")
            return []
    
    def clean_mask(self, mask, simplification_factor=None):
        """
        Clean annotation masks by:
        1. Smoothing polygon boundaries
        2. Filling small holes
        3. Removing tiny isolated mask regions
        
        Parameters:
        - mask: Binary mask (numpy array where 1 is the annotation, 0 is background)
        - simplification_factor: Higher values create more simplified polygons
        
        Returns:
        - Cleaned binary mask
        """
        try:
            if simplification_factor is None:
                simplification_factor = self.simplification_factor
            
            min_polygon_area = self.min_polygon_area
            max_hole_area = self.max_hole_area
                
            # Validate input mask and convert to standard format
            if not isinstance(mask, np.ndarray):
                mask = np.array(mask)
            if mask.size == 0:
                return np.zeros_like(mask)
                
            # Ensure mask is binary, explicitly specify uint8 data type
            mask_uint8 = np.ascontiguousarray((mask > 0).astype(np.uint8) * 255)
            
            # Find contours
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Create blank mask, explicitly specify as uint8 type
            clean_mask = np.zeros_like(mask_uint8, dtype=np.uint8)
            
            # Process each contour
            for contour in contours:
                try:
                    # Use Douglas-Peucker algorithm for polygon simplification
                    epsilon = simplification_factor * cv2.arcLength(contour, True)
                    approx_contour = cv2.approxPolyDP(contour, epsilon, True)
                    
                    # Ensure at least 3 points
                    if len(approx_contour) < 3:
                        approx_contour = contour
                    
                    # Draw simplified contour, ensure contour is appropriate type and format
                    cv2.fillPoly(clean_mask, [approx_contour], 255)
                except Exception as e:
                    print(f"Error processing contour: {str(e)}")
                    continue
            
            # Process holes
            try:
                contours, hierarchy = cv2.findContours(clean_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                
                if len(contours) > 0 and hierarchy is not None:
                    # Create mask copy for hole filling
                    hole_filled_mask = clean_mask.copy()
                    
                    for i, contour in enumerate(contours):
                        try:
                            # Check if it's a hole
                            if hierarchy[0][i][3] >= 0:  # Has parent contour, meaning it's a hole
                                area = cv2.contourArea(contour)
                                if area < max_hole_area:
                                    # Fill small holes, use fillPoly instead of drawContours
                                    cv2.fillPoly(hole_filled_mask, [contour], 255)
                        except Exception as e:
                            print(f"Error processing hole: {str(e)}")
                            continue
                    
                    clean_mask = hole_filled_mask
            except Exception as e:
                print(f"Error processing holes: {str(e)}")
            
            # Convert back to original format
            clean_mask_bin = clean_mask / 255.0
            return clean_mask_bin
        except Exception as e:
            print(f"Error in clean_mask: {str(e)}")
            return np.zeros_like(mask)
    
    def calculate_iou(self, mask1, mask2):
        """
        Calculate Intersection over Union between two masks
        
        Parameters:
        - mask1: First binary mask
        - mask2: Second binary mask
        
        Returns:
        - IoU score
        """
        try:
            # Validate input masks
            if not isinstance(mask1, np.ndarray) or not isinstance(mask2, np.ndarray):
                return 0.0
            if mask1.size == 0 or mask2.size == 0:
                return 0.0
                
            # Ensure masks are binary
            mask1 = (mask1 > 0).astype(np.uint8)
            mask2 = (mask2 > 0).astype(np.uint8)
            
            intersection = np.logical_and(mask1, mask2)
            union = np.logical_or(mask1, mask2)
            
            # Handle empty masks
            if np.sum(union) == 0:
                return 0.0
                
            return float(np.sum(intersection)) / float(np.sum(union))
        except Exception as e:
            print(f"Error calculating IoU: {str(e)}")
            return 0.0
    
    def process_dataset(self, output_json_path, simplification_factor=None):
        """
        Process the entire dataset and save as a new COCO JSON file with cleaned polygons
        
        Parameters:
        - output_json_path: Path to save the cleaned COCO JSON
        - simplification_factor: Override default simplification factor
        
        Returns:
        - Metrics dictionary
        """
        if simplification_factor is None:
            simplification_factor = self.simplification_factor
            
        new_data = deepcopy(self.data)
        new_anns = []

        # Add detailed statistics
        self.metrics['original_points'] = []
        self.metrics['cleaned_points'] = []
        self.metrics['point_reductions'] = []
        self.metrics['invalid_ann_ids'] = []
        self.metrics['invalid_ann_reasons'] = {}
        # iou_scores already initialized in __init__
        
        # Process each annotation
        for ann in tqdm(self.data['annotations'], desc="Processing annotations"):
            try:
                # Get image info
                img_info = self.coco.loadImgs(ann['image_id'])[0]
                if not img_info:
                    print(f"Warning: Could not load image info for ID {ann['image_id']}")
                    self.metrics['invalid_annotations'] += 1
                    self.metrics['invalid_ann_ids'].append(ann['id'])
                    self.metrics['invalid_ann_reasons'][ann['id']] = 'Image info not found'
                    continue
                    
                img_shape = (img_info['height'], img_info['width'])
                if not all(dim > 0 for dim in img_shape):
                    print(f"Warning: Invalid image dimensions for ID {ann['image_id']}")
                    self.metrics['invalid_annotations'] += 1
                    self.metrics['invalid_ann_ids'].append(ann['id'])
                    self.metrics['invalid_ann_reasons'][ann['id']] = 'Invalid image dimensions'
                    continue
                
                # Create a new annotation
                new_ann = deepcopy(ann)
                
                # Process segmentation based on type
                if isinstance(ann['segmentation'], list) and len(ann['segmentation']) > 0:
                    # Connect multi-segment polygons first
                    connected_segmentation = self.connect_multi_segment_polygons(ann['segmentation'])
                    
                    # Process each polygon separately
                    cleaned_segmentation = []
                    
                    for poly_idx, poly in enumerate(connected_segmentation):
                        try:
                            if not isinstance(poly, list) or len(poly) < 6:  # At least 3 points (6 coordinates)
                                print(f"  Warning: Invalid polygon format for annotation {ann['id']}")
                                self.metrics['invalid_annotations'] += 1
                                self.metrics['invalid_ann_ids'].append(ann['id'])
                                self.metrics['invalid_ann_reasons'][ann['id']] = 'Polygon points < 3'
                                continue
                                
                            original_points = len(poly) // 2
                            
                            # Clean the polygon
                            clean_poly = self.clean_polygon(poly, img_shape, simplification_factor)
                            
                            # If cleaned polygon is valid, add it
                            if self.validate_polygon(clean_poly):
                                # Ensure polygon is closed
                                clean_poly = self.ensure_closed_polygon(clean_poly)
                                
                                cleaned_segmentation.append(clean_poly)
                                
                                # Calculate metrics
                                simplified_points = len(clean_poly) // 2
                                point_reduction = (original_points - simplified_points) / original_points * 100 if original_points > 0 else 0
                                
                                # Convert polygons to masks for IoU calculation
                                try:
                                    poly_array = np.array(poly, dtype=np.float32).reshape(-1, 2)
                                    clean_poly_array = np.array(clean_poly, dtype=np.float32).reshape(-1, 2)
                                    
                                    # Check coordinates are within valid range
                                    if not (np.all(poly_array >= 0) and 
                                           np.all(poly_array[:, 0] < img_shape[1]) and 
                                           np.all(poly_array[:, 1] < img_shape[0])):
                                        print(f"  Warning: Polygon coordinates out of bounds for annotation {ann['id']}")
                                        self.metrics['invalid_annotations'] += 1
                                        self.metrics['invalid_ann_ids'].append(ann['id'])
                                        self.metrics['invalid_ann_reasons'][ann['id']] = 'Polygon coordinates out of bounds'
                                        # Save problematic image
                                        try:
                                            img_path = os.path.join(self.images_dir, img_info['file_name'])
                                            if os.path.exists(img_path):
                                                out_path = f"problem_images/out_of_bounds_{ann['id']}_{img_info['file_name']}"
                                                import shutil
                                                shutil.copy(img_path, out_path)
                                                # Optional: Draw polygon on image
                                                img = cv2.imread(img_path)
                                                cv2.polylines(img, [poly_array.astype(np.int32)], True, (0, 0, 255), 2)
                                                cv2.imwrite(out_path, img)
                                        except Exception as e:
                                            print(f"  Error saving problem image: {e}")
                                        continue
                                        
                                    original_mask = self.polygon_to_mask(poly_array, img_shape)
                                    clean_mask = self.polygon_to_mask(clean_poly_array, img_shape)
                                    iou = self.calculate_iou(original_mask, clean_mask)
                                    
                                    # If IoU is too low, use original polygon
                                    if iou < 0.8:  # Set IoU threshold to 0.9
                                        print(f"  Warning: IoU too low ({iou:.4f}) for annotation {ann['id']}, keeping original polygon")
                                        clean_poly = poly
                                        clean_poly_array = poly_array
                                        simplified_points = original_points
                                        point_reduction = 0.0
                                        # Recalculate IoU
                                        clean_mask = original_mask
                                        iou = 1.0
                                    
                                    # Update metrics
                                    self.metrics['total_annotations'] += 1
                                    self.metrics['cleaned_annotations'] += 1
                                    self.metrics['point_reduction'] += point_reduction
                                    self.metrics['iou_scores'].append(iou)
                                    # Detailed record
                                    self.metrics['original_points'].append(original_points)
                                    self.metrics['cleaned_points'].append(simplified_points)
                                    self.metrics['point_reductions'].append(point_reduction)
                                    if simplified_points < 3:
                                        print(f"  Warning: Simplified points < 3 for annotation {ann['id']}")
                                    if iou < 0.5:
                                        print(f"  Warning: IoU < 0.5 for annotation {ann['id']}")
                                except Exception as e:
                                    print(f"  Error calculating metrics for annotation {ann['id']}: {e}")
                                    self.metrics['invalid_annotations'] += 1
                                    self.metrics['invalid_ann_ids'].append(ann['id'])
                                    self.metrics['invalid_ann_reasons'][ann['id']] = f'Polygon metrics error: {e}'
                                    continue
                            else:
                                print(f"  Warning: Cleaned polygon is invalid for annotation {ann['id']}")
                                self.metrics['invalid_annotations'] += 1
                                self.metrics['invalid_ann_ids'].append(ann['id'])
                                self.metrics['invalid_ann_reasons'][ann['id']] = 'Cleaned polygon invalid'
                        except Exception as e:
                            print(f"  Error processing polygon for annotation {ann['id']}: {e}")
                            self.metrics['invalid_annotations'] += 1
                            self.metrics['invalid_ann_ids'].append(ann['id'])
                            self.metrics['invalid_ann_reasons'][ann['id']] = f'Polygon processing error: {e}'
                            continue
                    
                    # Skip if no valid cleaned polygons
                    if not cleaned_segmentation:
                        print(f"  Warning: No valid cleaned polygons for annotation {ann['id']}, fallback to original.")
                        # Directly keep original polygon
                        new_ann['segmentation'] = ann['segmentation']
                        new_anns.append(new_ann)
                        self.metrics['invalid_annotations'] += 1
                        self.metrics['invalid_ann_ids'].append(ann['id'])
                        self.metrics['invalid_ann_reasons'][ann['id']] = 'No valid cleaned polygons, fallback to original'
                        continue
                        
                    # Update annotation with cleaned polygons
                    new_ann['segmentation'] = cleaned_segmentation
                    new_anns.append(new_ann)
                    
                elif isinstance(ann['segmentation'], dict):
                    # RLE format - convert to polygon format
                    try:
                        # Convert RLE to mask
                        mask = self.coco.annToMask(ann)
                        # Extract polygon from mask
                        contours, _ = cv2.findContours(mask.astype(np.uint8), 
                                                     cv2.RETR_EXTERNAL, 
                                                     cv2.CHAIN_APPROX_SIMPLE)
                        
                        if not contours:
                            print(f"  Warning: No contours found in RLE for annotation {ann['id']}")
                            continue
                            
                        # Use largest contour
                        cnt = max(contours, key=cv2.contourArea)
                        # Apply Douglas-Peucker algorithm for polygon simplification
                        epsilon = simplification_factor * cv2.arcLength(cnt, True)
                        approx_cnt = cv2.approxPolyDP(cnt, epsilon, True)
                        
                        # Convert to COCO format polygon
                        polygon = approx_cnt.reshape(-1, 2).flatten().tolist()
                        
                        # Ensure polygon is closed
                        polygon = self.ensure_closed_polygon(polygon)
                        
                        # Calculate point count - use pixel count in mask as original points
                        original_points = len(cnt) // 2
                        simplified_points = len(approx_cnt) // 2
                        point_reduction = (original_points - simplified_points) / original_points * 100 if original_points > 0 else 0
                        
                        # Update annotation
                        new_ann['segmentation'] = [polygon]
                        new_anns.append(new_ann)
                        
                        # Update statistics
                        self.metrics['total_annotations'] += 1
                        self.metrics['cleaned_annotations'] += 1
                        self.metrics['original_points'].append(original_points)
                        self.metrics['cleaned_points'].append(simplified_points)
                        self.metrics['point_reductions'].append(point_reduction)
                        
                        # Calculate IoU
                        original_mask = mask
                        clean_mask = self.polygon_to_mask(approx_cnt, img_shape)
                        iou = self.calculate_iou(original_mask, clean_mask)
                        self.metrics['iou_scores'].append(iou)
                        
                    except Exception as e:
                        print(f"  Error converting RLE to polygon for annotation {ann['id']}: {e}")
                        self.metrics['invalid_annotations'] += 1
                        self.metrics['invalid_ann_ids'].append(ann['id'])
                        self.metrics['invalid_ann_reasons'][ann['id']] = f'RLE conversion error: {e}'
                    continue
                else:
                    print("  Keeping empty or unknown format annotation as is")
                    new_anns.append(new_ann)
                    self.metrics['total_annotations'] += 1
                    self.metrics['cleaned_annotations'] += 1
            except Exception as e:
                print(f"Error processing annotation {ann['id']}: {e}")
                self.metrics['invalid_annotations'] += 1
                self.metrics['invalid_ann_ids'].append(ann['id'])
                self.metrics['invalid_ann_reasons'][ann['id']] = f'General error: {e}'
                continue
        new_data['annotations'] = new_anns
        try:
            with open(output_json_path, 'w') as f:
                json.dump(new_data, f)
            print(f"\nProcessed dataset saved to {output_json_path}")
        except Exception as e:
            print(f"Error saving output file: {e}")
            return None
        if self.metrics['iou_scores']:
            print(f"Average IoU: {np.mean(self.metrics['iou_scores']):.4f}")
        valid_reductions = [r for r in self.metrics['point_reductions'] if r is not None and r >= 0]
        if valid_reductions:
            avg_reduction = sum(valid_reductions) / len(valid_reductions)
            print(f"Average point reduction: {avg_reduction:.2f}%")
        else:
            print("Average point reduction: 0.00%")
        return self.metrics

    def plot_metrics(self, save_path: Optional[str] = None) -> None:
        """
        Plot statistics about the cleaning process.
        """
        if not self.metrics['total_annotations']:
            print("No metrics available. Run process_dataset first.")
            return
        
        try:
            print("  Starting metrics visualization...")
            # Set matplotlib backend to Agg to ensure no window display
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import numpy as np
            from matplotlib.gridspec import GridSpec

            print("  Preparing data for visualization...")
            point_reductions = [r for r in self.metrics['point_reductions'] if r is not None]
            iou_scores = [iou for r, iou in zip(self.metrics['point_reductions'], self.metrics['iou_scores']) if r is not None]
            original_points_list = self.metrics.get('original_points', [])
            cleaned_points_list = self.metrics.get('cleaned_points', [])

            print("  Creating figure...")
            fig = plt.figure(figsize=(16, 10))
            gs = GridSpec(2, 2, figure=fig)

            print("  Plotting histograms...")
            # Plot point reduction percentage histogram
            ax1 = fig.add_subplot(gs[0, 0])
            ax1.hist(point_reductions, bins=20, color='steelblue', alpha=0.8)
            ax1.set_title('Point Reduction Percentage')
            ax1.set_xlabel('Reduction %')
            ax1.set_ylabel('Count')

            # Plot IoU histogram
            ax2 = fig.add_subplot(gs[0, 1])
            ax2.hist(iou_scores, bins=20, color='seagreen', alpha=0.8)
            ax2.set_title('Intersection over Union (IoU)')
            ax2.set_xlabel('IoU')
            ax2.set_ylabel('Count')

            print("  Plotting scatter plots...")
            # Plot original points vs simplified points scatter plot
            ax3 = fig.add_subplot(gs[1, 0])
            ax3.scatter(original_points_list, cleaned_points_list, alpha=0.6)
            max_val = max(original_points_list + cleaned_points_list)
            ax3.plot([0, max_val], [0, max_val], 'r--', label='y=x')
            ax3.set_title('Original vs Simplified Points')
            ax3.set_xlabel('Original Points')
            ax3.set_ylabel('Simplified Points')
            ax3.legend()

            # Plot IoU vs point reduction scatter plot
            ax4 = fig.add_subplot(gs[1, 1])
            ax4.scatter(point_reductions, iou_scores, alpha=0.6)
            ax4.set_title('IoU vs Point Reduction')
            ax4.set_xlabel('Point Reduction %')
            ax4.set_ylabel('IoU')

            print("  Adding statistics text...")
            # Add statistics text
            avg_point_reduction = np.mean(point_reductions) if point_reductions else 0
            avg_iou = np.mean(iou_scores) if iou_scores else 0
            stats_text = (
                f"Total Annotations: {self.metrics['total_annotations']}\n"
                f"Cleaned Annotations: {self.metrics['cleaned_annotations']}\n"
                f"Invalid Annotations: {self.metrics['invalid_annotations']}\n"
                f"Average Point Reduction: {avg_point_reduction:.2f}%\n"
                f"Average IoU: {avg_iou:.4f}"
            )
            fig.text(0.02, 0.02, stats_text, fontsize=12, ha='left', va='bottom',
                    bbox=dict(facecolor='white', alpha=0.7))

            extreme_text = (
                f"Extreme Cases:\n"
                f"Min IoU: {min(iou_scores):.4f}\n"
                f"Max IoU: {max(iou_scores):.4f}\n"
                f"Min Point Reduction: {min(point_reductions):.2f}%\n"
                f"Max Point Reduction: {max(point_reductions):.2f}%"
            )
            fig.text(0.02, 0.98, extreme_text, fontsize=12, ha='left', va='top',
                    bbox=dict(facecolor='white', alpha=0.7))

            print("  Adjusting layout...")
            plt.tight_layout(rect=[0, 0.07, 1, 1])

            print("  Saving figure...")
            # Save the figure
            save_path = save_path or 'metrics_visualization.png'
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"  Metrics visualization saved to {save_path}")

            print("  Closing figure...")
            plt.close()
            print("  Metrics visualization completed successfully.")

        except Exception as e:
            print(f"Error generating metrics visualization: {str(e)}")
            print("Skipping metrics visualization due to error.")
            import traceback
            traceback.print_exc()

    def visualize_coco_comparison(self, original_json_path: str, cleaned_json_path: str, 
                                image_dir: str, 
                                start_id: int = None,  # Start image ID
                                end_id: int = None,    # End image ID
                                specific_ids: List[int] = None,  # List of specific image IDs
                                max_images_per_row: int = 3,
                                save_path: str = None,  # Path to save the comparison visualization
                                show_plot: bool = True) -> None:  # Whether to show the plot
        """
        Visualize side-by-side comparisons of original and cleaned annotations.
        This function displays one pair of images at a time in the notebook.
        
        Args:
            original_json_path: Path to original COCO JSON file
            cleaned_json_path: Path to cleaned COCO JSON file
            image_dir: Directory containing images
            start_id: Start image ID (inclusive)
            end_id: End image ID (inclusive)
            specific_ids: List of specific image IDs to visualize
            max_images_per_row: Not used in this version, kept for compatibility
            save_path: Path to save the comparison visualization (if None, won't save)
            show_plot: Whether to display the plot (if False, only save)
        """
        def draw_annotations(ax, img, coco_dataset, anns, title, color_map=None):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis('off')
            if color_map is None:
                color_map = {}
                for ann in anns:
                    if ann['id'] not in color_map:
                        color_map[ann['id']] = (random.random(), random.random(), random.random())
            for ann in anns:
                color = color_map[ann['id']]
                if 'segmentation' in ann:
                    if isinstance(ann['segmentation'], list):
                        for seg in ann['segmentation']:
                            points = np.array(seg).reshape(-1, 2)
                            ax.fill(points[:, 0], points[:, 1], color=color, alpha=0.3)
                            ax.plot(points[:, 0], points[:, 1], color=color, linewidth=2)
                    else:
                        try:
                            mask = coco_dataset.annToMask(ann)
                            contours, _ = cv2.findContours(mask.astype(np.uint8), 
                                                         cv2.RETR_EXTERNAL, 
                                                         cv2.CHAIN_APPROX_SIMPLE)
                            for contour in contours:
                                if len(contour) > 0:
                                    contour_points = contour.reshape(-1, 2)
                                    if len(contour_points) > 2:
                                        ax.fill(contour_points[:, 0], contour_points[:, 1], color=color, alpha=0.3)
                                        ax.plot(contour_points[:, 0], contour_points[:, 1], color=color, linewidth=2)
                        except Exception as e:
                            print(f"Error drawing RLE mask for annotation {ann['id']}: {e}")
            return color_map

        # Load both COCO datasets
        original_coco = COCO(original_json_path)
        cleaned_coco = COCO(cleaned_json_path)
        original_img_ids = set(original_coco.getImgIds())
        cleaned_img_ids = set(cleaned_coco.getImgIds())
        common_img_ids = list(original_img_ids.intersection(cleaned_img_ids))
        common_img_ids.sort()
        if specific_ids is not None:
            selected_img_ids = [id for id in specific_ids if id in common_img_ids]
        elif start_id is not None and end_id is not None:
            start_idx = max(0, start_id - 1)
            end_idx = min(len(common_img_ids), end_id)
            selected_img_ids = common_img_ids[start_idx:end_idx]
            print(f"\nProcessing images {start_id} to {end_id} (total {len(selected_img_ids)} images)")
        else:
            selected_img_ids = common_img_ids
        if not selected_img_ids:
            print("No valid images found in the specified range.")
            return
        for img_id in selected_img_ids:
            try:
                print(f"\nProcessing image ID: {img_id}")
                img_info = original_coco.loadImgs(img_id)[0]
                img_path = Path(image_dir) / img_info['file_name']
                if not img_path.exists():
                    print(f"Warning: Image not found at {img_path}")
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    print(f"Warning: Could not read image at {img_path}")
                    continue
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                original_ann_ids = original_coco.getAnnIds(imgIds=img_id)
                cleaned_ann_ids = cleaned_coco.getAnnIds(imgIds=img_id)
                original_anns = original_coco.loadAnns(original_ann_ids)
                cleaned_anns = cleaned_coco.loadAnns(cleaned_ann_ids)
                if not original_anns or not cleaned_anns:
                    print(f"Warning: No annotations found for image ID {img_id}")
                    continue
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
                color_map = draw_annotations(ax1, img, original_coco, original_anns, 
                                            f"ID: {img_id} - Original ({len(original_anns)} anns)",
                                            color_map=None)
                draw_annotations(ax2, img, cleaned_coco, cleaned_anns, 
                                f"ID: {img_id} - Cleaned ({len(cleaned_anns)} anns)",
                                color_map=color_map)
                original_points = sum(count_points_in_ann(ann, original_coco) for ann in original_anns)
                cleaned_points = sum(count_points_in_ann(ann, cleaned_coco) for ann in cleaned_anns)
                reduction = (original_points - cleaned_points) / original_points * 100 if original_points > 0 else 0
                metrics_text = f"Points: {original_points} → {cleaned_points}\nReduction: {reduction:.1f}%"
                ax2.text(0.02, 0.98, metrics_text,
                        transform=ax2.transAxes,
                        fontsize=10,
                        verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                plt.suptitle(f"Image ID: {img_id} - {img_info['file_name']}", fontsize=14, y=0.95)
                plt.tight_layout()
                plt.subplots_adjust(top=0.9)
                if save_path:
                    save_dir = os.path.dirname(save_path)
                    if save_dir and not os.path.exists(save_dir):
                        os.makedirs(save_dir)
                    base_path = os.path.splitext(save_path)[0]
                    ext = os.path.splitext(save_path)[1]
                    current_save_path = f"{base_path}_img{img_id}{ext}"
                    plt.savefig(current_save_path, dpi=300, bbox_inches='tight')
                    print(f"Comparison saved to {current_save_path}")
                if show_plot:
                    plt.show()
                plt.close()
                print(f"Image ID: {img_id}")
                print(f"Original annotations: {len(original_anns)}")
                print(f"Cleaned annotations: {len(cleaned_anns)}")
                print(f"Points reduction: {reduction:.1f}%")
                print("-" * 50)
            except Exception as e:
                print(f"Error visualizing image ID {img_id}: {str(e)}")
                continue
        print("\nVisualization completed.")

    def visualize_invalid_annotations(self, original_json_path: str, cleaned_json_path: str, 
                                    image_dir: str, 
                                    save_path: str = None,
                                    images_per_group: int = 5) -> None:  # Each group shows 5 images
        """
        Save invalid annotations visualization without displaying.
        
        Args:
            original_json_path: Path to original COCO JSON file
            cleaned_json_path: Path to cleaned COCO JSON file
            image_dir: Directory containing images
            save_path: Path to save the visualization
            images_per_group: Number of images to show in each group
        """
        # Load both COCO datasets
        original_coco = COCO(original_json_path)
        cleaned_coco = COCO(cleaned_json_path)
        
        # Get all invalid annotation IDs
        invalid_ann_ids = self.metrics['invalid_ann_ids']
        if not invalid_ann_ids:
            print("No invalid annotations found.")
            return
        
        # Get unique image IDs that contain invalid annotations
        invalid_img_ids = set()
        for ann_id in invalid_ann_ids:
            ann = original_coco.loadAnns(ann_id)[0]
            invalid_img_ids.add(ann['image_id'])
        
        print(f"\nFound {len(invalid_img_ids)} images with invalid annotations")
        
        # Group image IDs
        sorted_img_ids = sorted(invalid_img_ids)
        num_groups = (len(sorted_img_ids) + images_per_group - 1) // images_per_group
        
        for group_idx in range(num_groups):
            start_idx = group_idx * images_per_group
            end_idx = min((group_idx + 1) * images_per_group, len(sorted_img_ids))
            current_group_ids = sorted_img_ids[start_idx:end_idx]
            
            # Create new figure
            fig = plt.figure(figsize=(20, 10 * len(current_group_ids)))
            
            # Process images in current group
            for idx, img_id in enumerate(current_group_ids):
                try:
                    # Get image info and path
                    img_info = original_coco.loadImgs(img_id)[0]
                    img_path = Path(image_dir) / img_info['file_name']
                    
                    if not img_path.exists():
                        print(f"Warning: Image not found at {img_path}")
                        continue
                    
                    # Read image
                    img = cv2.imread(str(img_path))
                    if img is None:
                        print(f"Warning: Could not read image at {img_path}")
                        continue
                    
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Get annotations
                    original_ann_ids = original_coco.getAnnIds(imgIds=img_id)
                    cleaned_ann_ids = cleaned_coco.getAnnIds(imgIds=img_id)
                    
                    original_anns = original_coco.loadAnns(original_ann_ids)
                    cleaned_anns = cleaned_coco.loadAnns(cleaned_ann_ids)
                    
                    # Create subplots
                    ax = plt.subplot(len(current_group_ids), 1, idx + 1)
                    
                    # Draw image and annotations
                    title = f"Image ID: {img_id} - File: {img_info['file_name']}"
                    self.draw_annotations(ax, img, original_coco, original_anns, title)
                    
                    # Add invalid annotation information
                    invalid_anns = [ann for ann in original_anns if ann['id'] in invalid_ann_ids]
                    if invalid_anns:
                        invalid_info = f"Invalid annotations: {len(invalid_anns)}\n"
                        for ann in invalid_anns:
                            reason = self.metrics['invalid_ann_reasons'].get(ann['id'], 'Unknown reason')
                            invalid_info += f"ID {ann['id']}: {reason}\n"
                        ax.text(0.02, 0.02, invalid_info,
                                transform=ax.transAxes,
                                fontsize=8,
                                color='red',
                                verticalalignment='bottom',
                                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                
                except Exception as e:
                    print(f"Error visualizing image ID {img_id}: {str(e)}")
                    continue
            
            # Add overall title
            plt.suptitle(f"Invalid Annotations Group {group_idx + 1}/{num_groups}", fontsize=16, y=0.95)
            
            # Adjust layout
            plt.tight_layout()
            plt.subplots_adjust(top=0.9)
            
            # Save visualization
            if save_path:
                # Generate different file name for each group
                base_path = os.path.splitext(save_path)[0]
                ext = os.path.splitext(save_path)[1]
                current_save_path = f"{base_path}_group{group_idx + 1}{ext}"
                
                save_dir = os.path.dirname(current_save_path)
                if save_dir and not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                
                plt.savefig(current_save_path, dpi=300, bbox_inches='tight')
                print(f"Invalid annotations group {group_idx + 1} saved to {current_save_path}")
            
            plt.close()
        
        # Save detailed report
        if save_path:
            report_path = os.path.splitext(save_path)[0] + '_report.txt'
            with open(report_path, 'w') as f:
                f.write("Invalid Annotations Report\n")
                f.write("=" * 50 + "\n\n")
                
                f.write(f"Total invalid annotations: {len(invalid_ann_ids)}\n")
                f.write(f"Total images affected: {len(invalid_img_ids)}\n\n")
                
                for img_id in sorted(invalid_img_ids):
                    f.write(f"Image ID: {img_id}\n")
                    f.write("-" * 30 + "\n")
                    img_anns = [ann for ann in original_coco.loadAnns(original_coco.getAnnIds(imgIds=img_id))
                               if ann['id'] in invalid_ann_ids]
                    for ann in img_anns:
                        reason = self.metrics['invalid_ann_reasons'].get(ann['id'], 'Unknown reason')
                        f.write(f"Annotation ID {ann['id']}: {reason}\n")
                    f.write("\n")
            
            print(f"Detailed report saved to {report_path}")

    def draw_annotations(self, ax, img, coco_dataset, anns, title, color_map=None):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis('off')
        if color_map is None:
            color_map = {}
            for ann in anns:
                if ann['id'] not in color_map:
                    color_map[ann['id']] = (random.random(), random.random(), random.random())
        for ann in anns:
            color = color_map[ann['id']]
            if 'segmentation' in ann:
                if isinstance(ann['segmentation'], list):
                    for seg in ann['segmentation']:
                        points = np.array(seg).reshape(-1, 2)
                        ax.fill(points[:, 0], points[:, 1], color=color, alpha=0.3)
                        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=2)
                else:
                    try:
                        mask = coco_dataset.annToMask(ann)
                        contours, _ = cv2.findContours(mask.astype(np.uint8), 
                                                     cv2.RETR_EXTERNAL, 
                                                     cv2.CHAIN_APPROX_SIMPLE)
                        for contour in contours:
                            # Ensure contour is correctly flattened
                            if len(contour) > 0:
                                # Modify this line - correctly handle OpenCV's contour format
                                contour_points = contour.reshape(-1, 2)
                                if len(contour_points) > 2:
                                    ax.fill(contour_points[:, 0], contour_points[:, 1], color=color, alpha=0.3)
                                    ax.plot(contour_points[:, 0], contour_points[:, 1], color=color, linewidth=2)
                    except Exception as e:
                        print(f"Error drawing RLE mask for annotation {ann['id']}: {e}")
        return color_map

    def visualize_extreme_cases(self, original_json_path, cleaned_json_path, image_dir, save_path):
        """
        Visualize extreme cases, especially those with negative point reduction.
        
        Parameters:
        - original_json_path: Path to original annotation JSON
        - cleaned_json_path: Path to cleaned annotation JSON
        - image_dir: Image directory
        - save_path: Path to save the report
        """
        # Create problem images directory
        os.makedirs('problem_images', exist_ok=True)
        neg_reduction_dir = os.path.join('problem_images', 'negative_reduction')
        os.makedirs(neg_reduction_dir, exist_ok=True)
        
        # Collect extreme cases
        extreme_cases = {
            'low_iou': [],       # IoU < 0.5
            'few_points': [],    # Points after cleaning < 3
            'negative_reduction': []  # Point reduction < 0
        }
        
        # Analyze all annotations
        print("Analyzing annotations for extreme cases...")
        
        # Collect extreme case indices
        for i, (red, pts, iou) in enumerate(zip(
            self.metrics['point_reductions'], 
            self.metrics['cleaned_points'], 
            self.metrics['iou_scores'])):
            
            if red < 0:  # Point reduction less than 0
                extreme_cases['negative_reduction'].append(i)
                
            if pts < 3:  # Points after cleaning less than 3
                extreme_cases['few_points'].append(i)
                
            if iou < 0.5:  # IoU less than 0.5
                extreme_cases['low_iou'].append(i)
        
        # Output statistics
        print(f"Found extreme cases:")
        print(f"- Negative reduction: {len(extreme_cases['negative_reduction'])}")
        print(f"- Few points (<3): {len(extreme_cases['few_points'])}")
        print(f"- Low IoU (<0.5): {len(extreme_cases['low_iou'])}")
        
        if not extreme_cases['negative_reduction']:
            print("No negative reduction cases found.")
            return
            
        # Load COCO data
        original_coco = COCO(original_json_path)
        cleaned_coco = COCO(cleaned_json_path)
        
        # Process cases with negative point reduction
        print(f"\nGenerating visualizations for {len(extreme_cases['negative_reduction'])} negative reduction cases...")
        
        # Create index to ID mapping
        idx_to_ann_id = {}
        for i, ann in enumerate(self.data['annotations']):
            idx_to_ann_id[i] = ann['id']
        
        # Generate image comparisons
        for case_idx, data_idx in enumerate(extreme_cases['negative_reduction']):
            try:
                # Get annotation ID
                if data_idx not in idx_to_ann_id:
                    continue
                    
                ann_id = idx_to_ann_id[data_idx]
                
                # Find original annotation
                original_ann = None
                for ann in self.data['annotations']:
                    if ann['id'] == ann_id:
                        original_ann = ann
                        break
                
                if not original_ann:
                    continue
                
                # Get image ID and info
                img_id = original_ann['image_id']
                img_info = original_coco.loadImgs(img_id)[0]
                
                # Read image
                img_path = os.path.join(image_dir, img_info['file_name'])
                if not os.path.exists(img_path):
                    print(f"  Warning: Image not found at {img_path}")
                    continue
                
                img = cv2.imread(img_path)
                if img is None:
                    print(f"  Warning: Could not read image at {img_path}")
                    continue
                
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Get cleaned annotation
                cleaned_anns = cleaned_coco.loadAnns(cleaned_coco.getAnnIds(imgIds=img_id))
                cleaned_ann = None
                for ann in cleaned_anns:
                    if ann['id'] == ann_id:
                        cleaned_ann = ann
                        break
                
                # Create visualization
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
                
                # Show original annotation
                ax1.imshow(img)
                ax1.set_title(f"Original - Ann ID: {ann_id}")
                ax1.axis('off')
                
                # Draw original annotation
                if 'segmentation' in original_ann:
                    if isinstance(original_ann['segmentation'], list):
                        orig_points_total = sum(count_points_in_ann(seg, original_coco) for seg in original_ann['segmentation'])
                        ax1.text(10, 30, f"Points: {orig_points_total}", fontsize=12, 
                                 bbox=dict(facecolor='white', alpha=0.7))
                    else:
                        try:
                            mask = original_coco.annToMask(original_ann)
                            ax1.imshow(mask, alpha=0.5, cmap='Blues')
                            orig_points_total = sum(count_points_in_ann(ann, original_coco) for ann in original_anns)
                            ax1.text(10, 30, f"Points: {orig_points_total}", fontsize=12,
                                     bbox=dict(facecolor='white', alpha=0.7))
                        except Exception as e:
                            print(f"  Error displaying original RLE: {e}")
                
                # Show cleaned annotation
                ax2.imshow(img)
                ax2.set_title(f"Cleaned - Ann ID: {ann_id}")
                ax2.axis('off')
                
                # Draw cleaned annotation
                if cleaned_ann and 'segmentation' in cleaned_ann:
                    if isinstance(cleaned_ann['segmentation'], list):
                        cleaned_points_total = sum(count_points_in_ann(seg, cleaned_coco) for seg in cleaned_ann['segmentation'])
                        ax2.text(10, 30, f"Points: {cleaned_points_total}", fontsize=12,
                                 bbox=dict(facecolor='white', alpha=0.7))
                    else:
                        try:
                            mask = cleaned_coco.annToMask(cleaned_ann)
                            ax2.imshow(mask, alpha=0.5, cmap='Reds')
                            cleaned_points_total = sum(count_points_in_ann(ann, cleaned_coco) for ann in cleaned_anns)
                            ax2.text(10, 30, f"Points: {cleaned_points_total}", fontsize=12,
                                     bbox=dict(facecolor='white', alpha=0.7))
                        except Exception as e:
                            print(f"  Error displaying cleaned RLE: {e}")
                
                # Add metrics information
                reduction = self.metrics['point_reductions'][data_idx]
                fig.suptitle(f"Negative Point Reduction: {reduction:.2f}%", fontsize=16)
                
                # Save image
                save_file = os.path.join(neg_reduction_dir, f"negative_reduction_{case_idx+1}_{ann_id}.png")
                plt.tight_layout()
                plt.savefig(save_file, dpi=150, bbox_inches='tight')
                plt.close()
                
                print(f"  Saved visualization {case_idx+1}/{len(extreme_cases['negative_reduction'])}")
            
            except Exception as e:
                print(f"  Error processing case {case_idx+1}: {e}")
                import traceback
                traceback.print_exc()
        
        # Generate summary report
        if save_path:
            # Create directory
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
            
            # Generate summary plot
            try:
                print("\nGenerating summary report...")
                fig, ax = plt.subplots(figsize=(10, 6))
                
                # Create bar chart
                categories = ['Negative Reduction', 'Few Points', 'Low IoU']
                values = [
                    len(extreme_cases['negative_reduction']),
                    len(extreme_cases['few_points']),
                    len(extreme_cases['low_iou'])
                ]
                
                ax.bar(categories, values, color=['red', 'orange', 'blue'])
                ax.set_title('Extreme Cases Summary', fontsize=14)
                ax.set_ylabel('Count')
                
                # Add value labels
                for i, v in enumerate(values):
                    ax.text(i, v + 0.5, str(v), ha='center')
                
                plt.tight_layout()
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                # Create text report
                report_path = os.path.splitext(save_path)[0] + "_report.txt"
                with open(report_path, 'w') as f:
                    f.write("Extreme Cases Report\n")
                    f.write("===================\n\n")
                    
                    f.write(f"Total negative reduction cases: {len(extreme_cases['negative_reduction'])}\n")
                    f.write(f"Total few points cases: {len(extreme_cases['few_points'])}\n")
                    f.write(f"Total low IoU cases: {len(extreme_cases['low_iou'])}\n\n")
                    
                    f.write("Details of negative reduction cases:\n")
                    f.write("==================================\n\n")
                    
                    for i, idx in enumerate(extreme_cases['negative_reduction'][:50]):  # Show at most 50
                        if idx < len(self.metrics['point_reductions']):
                            orig_pts = self.metrics['original_points'][idx]
                            clean_pts = self.metrics['cleaned_points'][idx]
                            red = self.metrics['point_reductions'][idx]
                            
                            f.write(f"Case {i+1}:\n")
                            f.write(f"  Original points: {orig_pts}\n")
                            f.write(f"  Cleaned points: {clean_pts}\n")
                            f.write(f"  Point increase: {abs(red):.2f}%\n")
                            if idx in idx_to_ann_id:
                                f.write(f"  Annotation ID: {idx_to_ann_id[idx]}\n")
                            f.write("\n")
                
                print(f"Summary report saved to {save_path}")
                print(f"Detailed report saved to {report_path}")
                
            except Exception as e:
                print(f"Error generating summary report: {e}")
                import traceback
                traceback.print_exc()
        
        print("\nExtreme cases visualization completed.")

def clean_coco_annotations(input_json_path, output_json_path, images_dir, 
                           min_polygon_area=100, max_hole_area=50, 
                           simplification_factor=0.002):
    """
    Convenience function to clean COCO annotations
    
    Parameters:
    - input_json_path: Path to input COCO JSON file
    - output_json_path: Path to save output COCO JSON file
    - images_dir: Directory containing the images
    - min_polygon_area: Minimum area for a polygon to be kept
    - max_hole_area: Maximum area for a hole to be filled
    - simplification_factor: Higher values create more simplified polygons
    
    Returns:
    - Metrics dictionary
    """
    cleaner = PolygonAnnotationCleaner(
        coco_json_path=input_json_path,
        images_dir=images_dir,
        min_polygon_area=min_polygon_area,
        max_hole_area=max_hole_area,
        simplification_factor=simplification_factor
    )
    
    return cleaner.process_dataset(output_json_path, simplification_factor)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Clean COCO format polygon annotations")
    parser.add_argument("--input", required=True, help="Input COCO JSON file")
    parser.add_argument("--output", required=True, help="Output COCO JSON file")
    parser.add_argument("--images", required=True, help="Directory containing images")
    parser.add_argument("--min-area", type=int, default=100, help="Minimum polygon area")
    parser.add_argument("--max-hole", type=int, default=50, help="Maximum hole area")
    parser.add_argument("--simplify", type=float, default=0.002, help="Simplification factor")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of sample images for visualization")
    parser.add_argument("--save-plots", type=str, default=None, help="Path to save metrics plots")
    # New parameter for controlling image comparison display
    parser.add_argument("--start-id", type=int, default=None, help="Start image ID for comparison")
    parser.add_argument("--end-id", type=int, default=None, help="End image ID for comparison")
    parser.add_argument("--specific-ids", type=str, default=None, help="Comma-separated list of specific image IDs")
    parser.add_argument("--max-images-per-row", type=int, default=3, help="Maximum number of image pairs per row")
    parser.add_argument("--save-comparison", type=str, default=None, help="Path to save comparison visualization")
    parser.add_argument("--show-comparison", type=bool, default=True, help="Whether to show comparison plot")
    parser.add_argument("--save-invalid", type=str, default=None,
                       help="Path to save invalid annotations visualization")
    parser.add_argument("--images-per-group", type=int, default=5,
                       help="Number of images to show in each group for invalid annotations")
    parser.add_argument("--save-extreme-cases", type=str, default=None,
                       help="Path to save extreme cases visualization")
    
    args = parser.parse_args()
    
    # Create cleaner instance
    cleaner = PolygonAnnotationCleaner(
        coco_json_path=args.input,
        images_dir=args.images,
        min_polygon_area=args.min_area,
        max_hole_area=args.max_hole,
        simplification_factor=args.simplify
    )
    
    # Process the dataset
    print("\nProcessing dataset...")
    cleaner.process_dataset(args.output, args.simplify)
    
    # Plot metrics - this part must be executed and saved
    print("\nGenerating metrics visualization...")
    try:
        cleaner.plot_metrics(save_path='metrics_visualization.png')
    except Exception as e:
        print(f"Error in plot_metrics: {str(e)}")
        import traceback
        traceback.print_exc()
    
    # Show comparison visualizations - this part is optional
    if args.start_id is not None or args.end_id is not None or args.specific_ids is not None:
        print("\nGenerating comparison visualizations...")
        # Process specific_ids parameter
        specific_ids = None
        if args.specific_ids:
            specific_ids = [int(id) for id in args.specific_ids.split(',')]
        
        cleaner.visualize_coco_comparison(
            original_json_path=args.input,
            cleaned_json_path=args.output,
            image_dir=args.images,
            start_id=args.start_id,
            end_id=args.end_id,
            specific_ids=specific_ids,
            max_images_per_row=args.max_images_per_row,
            save_path=args.save_comparison,
            show_plot=args.show_comparison
        ) 
    
    # Modify call to visualize invalid annotations
    if args.save_invalid:
        print("\nGenerating invalid annotations visualization...")
        cleaner.visualize_invalid_annotations(
            original_json_path=args.input,
            cleaned_json_path=args.output,
            image_dir=args.images,
            save_path=args.save_invalid,
            images_per_group=args.images_per_group
        ) 
    # Save extreme cases visualization
    if args.save_extreme_cases:
        print("\nGenerating extreme cases visualization...")
        cleaner.visualize_extreme_cases(
            original_json_path=args.input,
            cleaned_json_path=args.output,
            image_dir=args.images,
            save_path=args.save_extreme_cases
        )