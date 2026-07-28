import json

from flask import Flask, render_template, request, jsonify, redirect, url_for
import cv2
import numpy as np
import os
import torch
from datetime import datetime, date
import base64
from io import BytesIO
from PIL import Image

from src.face_detection import FaceDetector
from src.embedding import FaceEmbedder
from src.database import FaceDatabase
from src.attendance import AttendanceManager
from src.utils import draw_bounding_boxes, save_image, get_timestamp

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'data/registered_users'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize components
face_detector = FaceDetector()
face_embedder = FaceEmbedder()
face_db = FaceDatabase()
attendance_manager = AttendanceManager()

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        try:
            name = request.form.get('name')
            user_id = request.form.get('user_id')

            if not name or not user_id:
                return render_template('register.html', error='Name and User ID are required')

            # Handle both uploaded image and webcam capture
            if 'image' in request.files and request.files['image'].filename:
                image_file = request.files['image']
                image = np.frombuffer(image_file.read(), np.uint8)
                image = cv2.imdecode(image, cv2.IMREAD_COLOR)
            elif 'webcam' in request.form:
                # Process base64 encoded image from webcam
                encoded_image = request.form['webcam'].split(',')[1]
                decoded_image = base64.b64decode(encoded_image)
                image = Image.open(BytesIO(decoded_image))
                image = np.array(image)
            else:
                return render_template('register.html', error='No image provided')

            # Convert to RGB if needed
            if image.shape[2] == 3:  # Check if image has 3 channels
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Detect faces
            boxes, probs = face_detector.detect_faces(image)

            if boxes is None or len(boxes) == 0:
                return render_template('register.html', error='No face detected in the image')

            # Extract faces
            face_images = face_detector.extract_faces(image)

            if face_images is None or len(face_images) == 0:
                return render_template('register.html', error='Failed to extract face')

            # Get embedding from the first face
            face_image = face_images[0]
            embedding = face_embedder.get_embedding(face_image)

            if embedding is None:
                return render_template('register.html', error='Failed to generate face embedding')

            # Save to database
            face_db.add_face(user_id, name, embedding)

            # Additionally, save the embedding to models/embeddings directory
            os.makedirs('models/embeddings', exist_ok=True)
            embedding_file = os.path.join('models/embeddings', f"{user_id}.npy")
            np.save(embedding_file, embedding)
            print(f"Saved embedding to {embedding_file}")

            # Save user info
            user_info_file = os.path.join('models/embeddings', f"{user_id}_info.json")
            with open(user_info_file, 'w') as f:
                json.dump({
                    "user_id": user_id,
                    "name": name,
                    "registration_time": datetime.now().isoformat()
                }, f)

            # Save the face image for reference
            os.makedirs('data/registered_users', exist_ok=True)
            timestamp = get_timestamp()
            filename = f"{user_id}_{timestamp}.jpg"

            # Convert tensor to numpy array for saving
            if isinstance(face_image, torch.Tensor):
                face_image_np = face_image.permute(1, 2, 0).cpu().numpy()
                face_image_np = (face_image_np * 255).astype(np.uint8)
                face_image_np = cv2.cvtColor(face_image_np, cv2.COLOR_RGB2BGR)
                cv2.imwrite(os.path.join('data/registered_users', filename), face_image_np)

            return redirect(url_for('users'))

        except Exception as e:
            print(f"Registration error: {str(e)}")
            return render_template('register.html', error=f'An error occurred: {str(e)}')

    return render_template('register.html')

@app.route('/users')
def users():
    user_list = face_db.list_all_users()
    return render_template('users.html', users=user_list)


@app.route('/attendance', methods=['GET', 'POST'])
def attendance():
    if request.method == 'POST':
        try:
            # Process image (from webcam or file upload)
            if 'image' in request.files and request.files['image'].filename:
                image_file = request.files['image']
                image = np.frombuffer(image_file.read(), np.uint8)
                image = cv2.imdecode(image, cv2.IMREAD_COLOR)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            elif 'webcam' in request.form:
                encoded_image = request.form['webcam'].split(',')[1]
                decoded_image = base64.b64decode(encoded_image)
                image = Image.open(BytesIO(decoded_image))
                image = np.array(image)
                if image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                return jsonify({'error': 'No image provided'})

            print("Processing attendance - detecting faces...")

            # Detect faces
            boxes, probs = face_detector.detect_faces(image)

            if boxes is None or len(boxes) == 0:
                return jsonify({'error': 'No face detected in the image'})

            print(f"Detected {len(boxes)} faces with confidence: {probs}")

            # Extract faces
            face_images = face_detector.extract_faces(image)

            if face_images is None or len(face_images) == 0:
                return jsonify({'error': 'Failed to extract face'})

            # Get embedding
            face_image = face_images[0] if isinstance(face_images, list) else face_images
            embedding = face_embedder.get_embedding(face_image)

            if embedding is None:
                return jsonify({'error': 'Failed to generate face embedding'})

            print("Generated face embedding. Searching for matches...")

            # Try the database class first
            match = face_db.search_face(embedding, threshold=0.7)

            # If no match found, stop here
            if match is None:
                return jsonify({'error': 'No matching face found. Please register first.'})

            # Mark attendance
            user_id = match.get('user_id')
            name = match.get('name')

            print(f"Match found: {name} (ID: {user_id})")

            status, timestamp = attendance_manager.mark_attendance(user_id, name)

            return jsonify({
                'success': True,
                'user_id': user_id,
                'name': name,
                'status': status,
                'time': timestamp.strftime('%H:%M:%S')
            })

        except Exception as e:
            print(f"Attendance error: {str(e)}")
            return jsonify({'error': f'An error occurred: {str(e)}'})

    # GET request - show attendance page
    today = date.today()
    attendance_data = attendance_manager.get_daily_attendance()
    return render_template('attendance.html', attendance=attendance_data, date=today)


# Add this function for direct file comparison
def direct_file_search(embedding, threshold=0.7):
    """Search for a face by directly comparing with stored embeddings"""
    try:
        embeddings_dir = "models/embeddings"
        if not os.path.exists(embeddings_dir):
            return None

        best_match = None
        best_score = float('inf')

        for filename in os.listdir(embeddings_dir):
            if filename.endswith('.npy'):
                user_id = filename.split('.')[0]

                # Load embedding
                file_path = os.path.join(embeddings_dir, filename)
                stored_embedding = np.load(file_path)

                # Load user info
                info_file = os.path.join(embeddings_dir, f"{user_id}_info.json")
                if os.path.exists(info_file):
                    with open(info_file, 'r') as f:
                        user_info = json.load(f)
                else:
                    user_info = {"user_id": user_id, "name": user_id}

                # Calculate cosine similarity
                norm_a = np.linalg.norm(embedding)
                norm_b = np.linalg.norm(stored_embedding)
                similarity = 1 - np.dot(embedding, stored_embedding) / (norm_a * norm_b)

                print(f"Direct comparison with {user_info['name']} (ID: {user_id}): similarity = {similarity}")

                if similarity < best_score:
                    best_score = similarity
                    best_match = user_info

        if best_match and best_score <= threshold:
            print(f"Best match from direct file comparison: {best_match['name']} with score {best_score}")
            return best_match

        return None
    except Exception as e:
        print(f"Error in direct file search: {str(e)}")
        return None

@app.route('/reports')
def reports():
    # Generate attendance reports
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    if start_date:
        start_date = datetime.strptime(start_date, '%Y-%m-%d').date()
    else:
        start_date = None
        
    if end_date:
        end_date = datetime.strptime(end_date, '%Y-%m-%d').date()
    else:
        end_date = None
        
    report = attendance_manager.get_attendance_report(start_date, end_date)
    return render_template('reports.html', report=report)

if __name__ == '__main__':
    app.run(debug=True)
