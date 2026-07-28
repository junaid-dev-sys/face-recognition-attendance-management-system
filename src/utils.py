import os
import cv2
import numpy as np
import uuid
import torch
from datetime import datetime

def save_image(image, directory, filename=None):
    """Save an image to the specified directory"""
    os.makedirs(directory, exist_ok=True)
    
    if filename is None:
        filename = f"{uuid.uuid4()}.jpg"
    
    path = os.path.join(directory, filename)
    
    # Convert from RGB to BGR for OpenCV
    if isinstance(image, torch.Tensor):
        image = image.permute(1, 2, 0).cpu().numpy()
        image = (image * 255).astype(np.uint8)
        
    if image.shape[2] == 3:  # RGB to BGR
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
    cv2.imwrite(path, image)
    return path

def draw_bounding_boxes(image, boxes):
    """Draw bounding boxes on an image"""
    image_copy = image.copy()
    
    if boxes is None or len(boxes) == 0:
        return image_copy
        
    for box in boxes:
        # Convert box coordinates to integers
        box = [int(coord) for coord in box]
        x1, y1, x2, y2 = box
        
        # Draw rectangle
        cv2.rectangle(image_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
    return image_copy

def get_timestamp():
    """Get current timestamp string"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")
