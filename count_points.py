import cv2
import numpy as np
from pycocotools.coco import COCO
from typing import Dict, Any

def count_points_in_ann(ann: Dict[str, Any], coco_dataset: COCO) -> int:
    """
    Uniformly calculate the number of points in annotations.
    For polygon annotations, count the number of vertices.
    For RLE annotations, count the number of contour points.
    """
    if "segmentation" not in ann:
        return 0
        
    if isinstance(ann["segmentation"], list):
        # For polygon annotations, count vertices of all polygons
        total_points = 0
        for seg in ann["segmentation"]:
            if len(seg) >= 6:  # Ensure it's a polygon (at least 3 points)
                total_points += len(seg) // 2
        return total_points
    else:
        # For RLE annotations, count contour points
        try:
            mask = coco_dataset.annToMask(ann)
            contours, _ = cv2.findContours(mask.astype(np.uint8), 
                                         cv2.RETR_EXTERNAL, 
                                         cv2.CHAIN_APPROX_SIMPLE)
            total_points = 0
            for contour in contours:
                if len(contour) > 0:
                    # Use approxPolyDP to simplify contour points
                    epsilon = 0.005 * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    total_points += len(approx)
            return total_points
        except Exception as e:
            print(f"Error counting points in RLE: {e}")
            return 0