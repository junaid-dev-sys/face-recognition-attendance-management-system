import torch
from facenet_pytorch import InceptionResnetV1
import numpy as np

class FaceEmbedder:
    def __init__(self, model_name='vggface2', device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = InceptionResnetV1(pretrained=model_name).to(device).eval()

    def get_embedding(self, face_image):
        """
        Get embedding vector for a face image
        """
        try:
            if face_image is None:
                return None

            # Ensure face image is a tensor and on the correct device
            if not isinstance(face_image, torch.Tensor):
                return None

            face_image = face_image.to(self.device)

            # Add batch dimension if needed
            if len(face_image.shape) == 3:
                face_image = face_image.unsqueeze(0)

            with torch.no_grad():
                embedding = self.model(face_image)

            return embedding.cpu().numpy().flatten()
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return None

    def get_embeddings(self, face_images):
        """
        Get embedding vectors for multiple face images
        """
        embeddings = []

        for face in face_images:
            embedding = self.get_embedding(face)
            if embedding is not None:
                embeddings.append(embedding)

        return embeddings
