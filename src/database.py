import json

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
import numpy as np
import os
import pickle
import uuid


class FaceDatabase:
    def __init__(self, collection_name="faces", vector_size=512):
        # Connect to Qdrant
        self.use_qdrant = True
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.embeddings_dir = "models/embeddings"
        os.makedirs(self.embeddings_dir, exist_ok=True)

        # Initialize Qdrant client and create collection
        self._init_qdrant()

    def _init_qdrant(self):
        """Initialize Qdrant client and create collection"""
        # Try multiple times to connect to Qdrant
        max_attempts = 3
        for attempt in range(max_attempts):
            try:
                print(f"Connecting to Qdrant (attempt {attempt + 1}/{max_attempts})...")
                self.client = QdrantClient(host="localhost", port=6333)

                # Check if collection exists
                collections = self.client.get_collections().collections
                collection_names = [collection.name for collection in collections]

                if self.collection_name not in collection_names:
                    print(f"Creating collection '{self.collection_name}'...")
                    self.client.recreate_collection(
                        collection_name=self.collection_name,
                        vectors_config=VectorParams(
                            size=self.vector_size,
                            distance=Distance.COSINE
                        )
                    )
                    print(f"Collection '{self.collection_name}' created successfully")
                else:
                    print(f"Collection '{self.collection_name}' already exists")

                # If we get here, connection is successful
                return
            except Exception as e:
                print(f"Qdrant connection attempt {attempt + 1} failed: {e}")
                if attempt < max_attempts - 1:
                    print("Retrying in 2 seconds...")
                    time.sleep(2)
                else:
                    print("All connection attempts failed. Falling back to file storage only.")
                    self.use_qdrant = False

    def add_face(self, user_id, name, embedding):
        """Add a face embedding to the database"""
        # Ensure embedding is a numpy array
        if not isinstance(embedding, np.ndarray):
            embedding = np.array(embedding)

        # Generate a unique ID
        point_id = str(uuid.uuid4())

        # Save to Qdrant if available
        if self.use_qdrant:
            try:
                # Add the face embedding
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=[
                        PointStruct(
                            id=point_id,
                            vector=embedding.tolist(),
                            payload={
                                "user_id": user_id,
                                "name": name
                            }
                        )
                    ]
                )
                print(f"Added face for {name} (ID: {user_id}) to Qdrant database")
            except Exception as e:
                print(f"Error adding to Qdrant: {e}")

        # Always save to file storage as backup
        try:
            # Save the embedding as .npy file
            embedding_file = os.path.join(self.embeddings_dir, f"{user_id}.npy")
            np.save(embedding_file, embedding)

            # Save user info as JSON
            info_file = os.path.join(self.embeddings_dir, f"{user_id}_info.json")
            with open(info_file, 'w') as f:
                json.dump({
                    "user_id": user_id,
                    "name": name
                }, f)

            print(f"Added face for {name} (ID: {user_id}) to file storage")
        except Exception as e:
            print(f"Error adding to file storage: {e}")

        return point_id

    def search_face(self, embedding, threshold=0.7):
        """Search for a face in the database

        Args:
            embedding: Face embedding vector
            threshold: Similarity threshold (lower is better for file comparison,
                      higher is better for Qdrant)

        Returns:
            Dictionary with user info if match found, None otherwise
        """
        # Ensure embedding is a numpy array
        if not isinstance(embedding, np.ndarray):
            embedding = np.array(embedding)

        # Try Qdrant first if available
        if self.use_qdrant:
            try:
                search_result = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=embedding.tolist(),
                    limit=1
                )

                if search_result:
                    top_match = search_result[0]
                    print(f"Match found in Qdrant: {top_match.payload.get('name')} with score {top_match.score}")

                    # IMPORTANT FIX: For Qdrant, HIGHER score is better (closer to 1.0)
                    # We check if the score is above our threshold (e.g., 0.3)
                    if top_match.score >= (1.0 - threshold):  # Convert to be compatible with threshold
                        print(f"Accepted match from Qdrant: {top_match.payload.get('name')} (score: {top_match.score})")
                        return top_match.payload
                    else:
                        print(f"Match score too low in Qdrant: {top_match.score} < {1.0 - threshold}")
                else:
                    print("No match found in Qdrant")

                print("Trying file storage instead")
            except Exception as e:
                print(f"Error searching in Qdrant: {e}")

        # Fall back to file storage
        return self._search_in_files(embedding, threshold)

    def _search_in_files(self, embedding, threshold=0.7):
        """Search for a face in file storage"""
        best_match = None
        best_score = float('inf')

        try:
            # Check if embeddings directory exists
            if not os.path.exists(self.embeddings_dir):
                print(f"Embeddings directory not found: {self.embeddings_dir}")
                return None

            # Iterate through all .npy files
            for filename in os.listdir(self.embeddings_dir):
                if filename.endswith('.npy'):
                    try:
                        user_id = filename.split('.')[0]

                        # Load the embedding
                        file_path = os.path.join(self.embeddings_dir, filename)
                        stored_embedding = np.load(file_path)

                        # Load user info
                        info_file = os.path.join(self.embeddings_dir, f"{user_id}_info.json")
                        if os.path.exists(info_file):
                            with open(info_file, 'r') as f:
                                user_info = json.load(f)
                        else:
                            user_info = {"user_id": user_id, "name": f"User {user_id}"}

                        # Calculate cosine similarity
                        similarity = self._cosine_similarity(embedding, stored_embedding)

                        print(
                            f"File comparison with {user_info.get('name')} (ID: {user_id}): similarity = {similarity}")

                        if similarity < best_score:
                            best_score = similarity
                            best_match = user_info
                    except Exception as e:
                        print(f"Error processing file {filename}: {e}")

            if best_match and best_score <= threshold:
                print(f"Best match from files: {best_match.get('name')} with score {best_score}")
                return best_match

            print(
                f"No match found in files (best score: {best_score if best_score != float('inf') else 'N/A'}, threshold: {threshold})")
            return None
        except Exception as e:
            print(f"Error in file search: {e}")
            return None

    def _cosine_similarity(self, a, b):
        """Calculate cosine similarity between two vectors"""
        return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def list_all_users(self):
        """List all users in the database"""
        users = {}

        # Try Qdrant first if available
        if self.use_qdrant:
            try:
                result = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=1000,
                    with_payload=True
                )

                for point in result[0]:
                    user_id = point.payload.get('user_id')
                    name = point.payload.get('name')
                    if user_id and name and user_id not in users:
                        users[user_id] = name

                print(f"Found {len(users)} users in Qdrant")
            except Exception as e:
                print(f"Error listing users from Qdrant: {e}")

        # Also check file storage (add any users not in Qdrant)
        try:
            file_users = {}
            for filename in os.listdir(self.embeddings_dir):
                if filename.endswith('_info.json'):
                    user_id = filename.split('_')[0]
                    file_path = os.path.join(self.embeddings_dir, filename)
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                    file_users[user_id] = data.get("name", f"User {user_id}")

            # Add file users to the result
            for user_id, name in file_users.items():
                if user_id not in users:
                    users[user_id] = name

            print(f"Found {len(file_users)} users in file storage")
        except Exception as e:
            print(f"Error listing users from files: {e}")

        return users
