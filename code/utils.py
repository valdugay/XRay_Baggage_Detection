import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict

# Class definitions
CLASS_NAMES = ['Hammer', 'Knife', 'Gun', 'Wrench', 'HandCuffs', 'Bullet']
CLASS_ID_MAP = {i: name for i, name in enumerate(CLASS_NAMES)}


def parse_yolo_label(label_file):
    """
    Parse YOLO format label file.
    Returns list of (class_id, x_center, y_center, width, height) normalized.
    """
    boxes = []
    if not label_file.exists():
        return boxes
    
    with open(label_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                class_id, x_center, y_center, width, height = map(float, parts)
                boxes.append({
                    'class_id': int(class_id),
                    'x_center': x_center,
                    'y_center': y_center,
                    'width': width,
                    'height': height
                })
    return boxes


def yolo_to_pixels(img_height, img_width, yolo_box):
    """
    Convert YOLO normalized coordinates to pixel coordinates.
    Returns (x1, y1, x2, y2) in pixel space.
    """
    x_center = yolo_box['x_center'] * img_width
    y_center = yolo_box['y_center'] * img_height
    width = yolo_box['width'] * img_width
    height = yolo_box['height'] * img_height
    
    x1 = int(x_center - width / 2)
    y1 = int(y_center - height / 2)
    x2 = int(x_center + width / 2)
    y2 = int(y_center + height / 2)
    
    return max(0, x1), max(0, y1), x2, y2


def pixels_to_yolo(img_height, img_width, x1, y1, x2, y2):
    """
    Convert pixel bounding box to YOLO normalized format.
    """
    x_center = ((x1 + x2) / 2) / img_width
    y_center = ((y1 + y2) / 2) / img_height
    width = (x2 - x1) / img_width
    height = (y2 - y1) / img_height
    
    return np.clip(x_center, 0, 1), np.clip(y_center, 0, 1), np.clip(width, 0, 1), np.clip(height, 0, 1)


def compute_iou(box1, box2):
    """
    Compute IoU between two boxes in pixel format (x1, y1, x2, y2).
    """
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0
    
    intersection = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0.0


def match_predictions_to_gt(predictions, ground_truth):
    """
    Greedy matching: each GT box matches best prediction of same class.
    Returns list of (iou, pred_idx, gt_idx) for matched pairs.
    """
    matches = []
    used_pred = set()
    
    for gt_idx, gt_box in enumerate(ground_truth):
        gt_class = gt_box['class_id']
        best_iou = 0.0
        best_pred_idx = -1
        
        for pred_idx, pred_box in enumerate(predictions):
            if pred_idx in used_pred:
                continue
            if pred_box['class_id'] != gt_class:
                continue
            
            iou = compute_iou(pred_box['pixels'], gt_box['pixels'])
            if iou > best_iou:
                best_iou = iou
                best_pred_idx = pred_idx
        
        if best_pred_idx != -1:
            matches.append((best_iou, best_pred_idx, gt_idx))
            used_pred.add(best_pred_idx)
    
    return matches


def compute_mean_iou(all_predictions, all_ground_truth):
    """
    Compute mean IoU across all images using greedy matching.
    Returns (mean_iou, per_class_iou).
    """
    image_scores = []
    per_class_ious = defaultdict(list)
    
    for img_id in all_ground_truth.keys():
        gt_boxes = all_ground_truth[img_id]
        pred_boxes = all_predictions.get(img_id, [])
        
        num_gt = len(gt_boxes)
        num_pred = len(pred_boxes)
        
        if num_gt == 0 and num_pred == 0:
            image_scores.append(1.0)
        elif num_gt == 0 or num_pred == 0:
            image_scores.append(0.0)
        else:
            matches = match_predictions_to_gt(pred_boxes, gt_boxes)
            total_iou = sum(iou for iou, _, _ in matches)
            image_score = total_iou / max(num_gt, num_pred)
            image_scores.append(image_score)
            
            for iou, pred_idx, gt_idx in matches:
                gt_class = gt_boxes[gt_idx]['class_id']
                per_class_ious[gt_class].append(iou)
    
    mean_iou = np.mean(image_scores) if image_scores else 0.0
    
    per_class = {}
    for class_id in range(len(CLASS_NAMES)):
        if per_class_ious[class_id]:
            per_class[CLASS_NAMES[class_id]] = np.mean(per_class_ious[class_id])
        else:
            per_class[CLASS_NAMES[class_id]] = 0.0
    
    return mean_iou, per_class
