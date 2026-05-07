import cv2
import face_recognition
import numpy as np
import os

# Path to the directory containing images of known people
KNOWN_FACES_DIR = "known_faces"

def load_known_faces():
    """Loads images from the known_faces directory and encodes them."""
    known_face_encodings = []
    known_face_names = []
    
    if not os.path.exists(KNOWN_FACES_DIR):
        os.makedirs(KNOWN_FACES_DIR)
        print(f"Created directory: {KNOWN_FACES_DIR}. Please add images here.")
        return [], []

    print("Loading known faces...")
    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            filepath = os.path.join(KNOWN_FACES_DIR, filename)
            
            # Extract name from filename (e.g., "john_doe.jpg" -> "John Doe")
            name = os.path.splitext(filename)[0].replace("_", " ").title()
            
            try:
                image = face_recognition.load_image_file(filepath)
                # Assume each image has at least one face, grab the first one
                encoding = face_recognition.face_encodings(image)[0]
                
                known_face_encodings.append(encoding)
                known_face_names.append(name)
                print(f"Loaded face for: {name}")
            except IndexError:
                print(f"Warning: No face found in {filename}. Skipping.")
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                
    return known_face_encodings, known_face_names


def main():
    print("=== Face Recognition System ===")
    known_face_encodings, known_face_names = load_known_faces()
    
    if not known_face_encodings:
        print("No known faces loaded. Exiting.")
        print(f"Please add some pictures (e.g., your_name.jpg) to the '{KNOWN_FACES_DIR}' folder and try again.")
        return

    # Initialize webcam
    print("Starting webcam...")
    video_capture = cv2.VideoCapture(0)
    
    if not video_capture.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Press 'q' to quit the application.")

    while True:
        # Grab a single frame of video
        ret, frame = video_capture.read()
        
        if not ret:
            print("Failed to grab frame")
            break

        # Resize frame to 1/4 size for faster face recognition processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

        # Convert the image from BGR color (which OpenCV uses) to RGB color (which face_recognition uses)
        rgb_small_frame = np.ascontiguousarray(small_frame[:, :, ::-1])

        # Find all the faces and face encodings in the current frame of video
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # See if the face is a match for the known face(s)
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
            name = "Unknown"

            # Use the known face with the smallest distance to the new face
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            # Scale back up face locations since the frame we detected in was scaled to 1/4 size
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Draw a box around the face
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            # Draw a label with a name below the face
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)

        # Display the resulting image
        cv2.imshow('Face Recognition Attendance', frame)

        # Hit 'q' on the keyboard to quit!
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release handle to the webcam
    video_capture.release()
    cv2.destroyAllWindows()
    print("Application closed.")

if __name__ == "__main__":
    main()
