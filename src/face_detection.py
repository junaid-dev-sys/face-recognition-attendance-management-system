import cv2
import torch
from facenet_pytorch import MTCNN
import numpy as np

class FaceDetector:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.mtcnn = MTCNN(
            keep_all=True,
            device=self.device,
            select_largest=False,
            min_face_size=20
        )
    
    def detect_faces(self, image):
        """
        Detect faces in an image and return bounding boxes
        """
        if isinstance(image, str):
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        boxes, probs = self.mtcnn.detect(image)
        
        if boxes is None:
            return [], []
        
        # Filter out low confidence detections
        valid_indices = [i for i, prob in enumerate(probs) if prob > 0.9]
        filtered_boxes = [boxes[i] for i in valid_indices]
        filtered_probs = [probs[i] for i in valid_indices]
        
        return filtered_boxes, filtered_probs

    def extract_faces(self, image):
        """
        Extract face images from an input image
        Returns a list of face tensors or None if no faces are found
        """
        try:
            face_images = self.mtcnn(image)

            if face_images is None:
                return []

            # Convert single tensor to list if only one face detected
            if not isinstance(face_images, list) and face_images.ndim == 3:
                return [face_images]

            # Convert tensor batch to list of individual tensors
            if not isinstance(face_images, list) and face_images.ndim == 4:
                return [face_images[i] for i in range(face_images.size(0))]

            return face_images
        except Exception as e:
            print(f"Error extracting faces: {e}")
            return []
