import json
import numpy as np
from pycocotools import mask as mask_util
import pandas as pd
from tqdm import tqdm
import os
import glob

def load_json(file_path):
    """Load JSON file with UTF-8 encoding"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_json(data, file_path):
    """Save JSON file with UTF-8 encoding"""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def find_coco_file():
    """Find COCO format annotation file"""
    # Possible filename patterns
    patterns = [
        '*.json',
        'instances_*.json',
        'annotations_*.json',
        'coco_*.json'
    ]
    
    # Search directories
    search_dirs = [
        '.',
        'annotations',
        'train',
        'dataset_siom_v0_unannotated'
    ]
    
    for directory in search_dirs:
        for pattern in patterns:
            files = glob.glob(os.path.join(directory, pattern))
            for file in files:
                try:
                    data = load_json(file)
                    # Check if it's COCO format
                    if 'annotations' in data and 'images' in data:
                        print(f"Found COCO annotation file: {file}")
                        return file
                except:
                    continue
    
    return None

def fix_rle_annotation(ann):
    """Try to fix a single RLE annotation"""
    try:
        rle = ann['segmentation']
        
        # 1. Validate RLE format
        if not isinstance(rle, dict):
            return False, "Invalid RLE format: not a dictionary"
            
        if 'counts' not in rle or 'size' not in rle:
            return False, "Invalid RLE format: missing counts or size"
            
        if not isinstance(rle['size'], list) or len(rle['size']) != 2:
            return False, "Invalid RLE format: size must be [height, width]"
            
        # 2. Process counts array
        if isinstance(rle['counts'], list):
            try:
                # Try to convert counts to integers, filter out invalid values
                counts = []
                for x in rle['counts']:
                    if x is None:
                        continue
                    try:
                        val = int(x)
                        if val < 0:
                            val = 0  # Convert negative values to 0
                        counts.append(val)
                    except (ValueError, TypeError):
                        continue
                        
                if not counts:  # If counts is empty, return failure
                    return False, "Empty counts list after conversion"
                    
                # Verify if the sum of counts array matches image size
                total_pixels = rle['size'][0] * rle['size'][1]
                if sum(counts) > total_pixels:
                    # If sum exceeds image size, normalize
                    scale = total_pixels / sum(counts)
                    counts = [int(x * scale) for x in counts]
                    
                # Create new RLE object
                new_rle = {
                    'counts': counts,
                    'size': rle['size']
                }
                
                # Try to decode
                try:
                    # Convert list format counts to bytes format
                    h, w = rle['size']
                    rle_obj = mask_util.frPyObjects([new_rle], h, w)[0]
                    mask = mask_util.decode(rle_obj)
                    
                    if not np.any(mask):  # Check if mask is empty
                        return False, "Empty mask after decoding"
                        
                    # Re-encode to standard format
                    new_rle = mask_util.encode(np.asfortranarray(mask))
                    if isinstance(new_rle['counts'], bytes):
                        new_rle['counts'] = new_rle['counts'].decode('utf-8')
                        
                    ann['segmentation'] = new_rle
                    return True, "Successfully fixed"
                    
                except Exception as e:
                    return False, f"Failed to decode/encode mask: {str(e)}"
                    
            except Exception as e:
                return False, f"Failed to process counts: {str(e)}"
                
        elif isinstance(rle['counts'], str):
            try:
                # Try to decode string format RLE
                mask = mask_util.decode(rle)
                if not np.any(mask):  # Check if mask is empty
                    return False, "Empty mask after decoding"
                    
                # Re-encode
                new_rle = mask_util.encode(np.asfortranarray(mask))
                if isinstance(new_rle['counts'], bytes):
                    new_rle['counts'] = new_rle['counts'].decode('utf-8')
                ann['segmentation'] = new_rle
                return True, "Successfully fixed"
            except Exception as e:
                return False, f"Failed to decode string RLE: {str(e)}"
                
        else:
            return False, f"Unknown counts type: {type(rle['counts'])}"
            
    except Exception as e:
        return False, f"General error: {str(e)}"

def fix_rle_annotations(input_json, output_json, failed_anns_csv=None):
    """
    Fix RLE annotations in a COCO format JSON file.
    
    Args:
        input_json (str): Path to input COCO JSON file
        output_json (str): Path to save fixed COCO JSON file
        failed_anns_csv (str, optional): Path to CSV file containing failed annotations info
    
    Returns:
        dict: Fixed COCO data
        pd.DataFrame: Fix results statistics
    """
    print(f"Processing file: {input_json}")
    coco_data = load_json(input_json)
    
    # Initialize fix results
    fix_results = []
    
    # If failed_anns_csv is provided, only process those annotations
    if failed_anns_csv and os.path.exists(failed_anns_csv):
        failed_anns = pd.read_csv(failed_anns_csv)
        annotations_to_process = failed_anns
        print(f"Processing {len(failed_anns)} failed annotations from {failed_anns_csv}")
    else:
        # Process all annotations
        annotations_to_process = pd.DataFrame([
            {'annotation_id': ann['id'], 'image_id': ann['image_id']} 
            for ann in coco_data['annotations']
        ])
        print(f"Processing all {len(annotations_to_process)} annotations")
    
    # Iterate through annotations
    for _, row in tqdm(annotations_to_process.iterrows(), total=len(annotations_to_process)):
        ann_id = row['annotation_id']
        image_id = row['image_id']
        
        # Find corresponding annotation in COCO data
        ann = next((a for a in coco_data['annotations'] if a['id'] == ann_id), None)
        if not ann:
            fix_results.append({
                'annotation_id': ann_id,
                'image_id': image_id,
                'status': 'Not found in COCO data',
                'error': 'Annotation not found'
            })
            continue
            
        # Try to fix
        success, message = fix_rle_annotation(ann)
        fix_results.append({
            'annotation_id': ann_id,
            'image_id': image_id,
            'status': 'Fixed' if success else 'Failed',
            'error': message
        })
    
    # Create results DataFrame
    results_df = pd.DataFrame(fix_results)
    
    # Save fix results
    results_csv = output_json.replace('.json', '_fix_results.csv')
    results_df.to_csv(results_csv, index=False)
    
    # Count fix results
    total = len(fix_results)
    fixed = sum(1 for r in fix_results if r['status'] == 'Fixed')
    failed = total - fixed
    
    print(f"\nFix Results Statistics:")
    print(f"Total: {total}")
    print(f"Successfully Fixed: {fixed}")
    print(f"Failed: {failed}")
    
    # Save fixed COCO data
    save_json(coco_data, output_json)
    print(f"\nFixed COCO data saved to: {output_json}")
    print(f"Fix results saved to: {results_csv}")
    
    return coco_data, results_df

if __name__ == '__main__':
    # Example usage
    input_file = 'siom-polytool-annotated-v0-50imgs/output.json'
    output_file = 'siom-polytool-annotated-v0-50imgs/output_fixed.json'
    failed_anns_file = 'failed_rle_annotations.csv'
    
    fix_rle_annotations(input_file, output_file, failed_anns_file) 