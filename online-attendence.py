import cv2
import pandas as pd
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace
from datetime import datetime
import os
import glob


class FaceAttendanceSystem:
    def __init__(self, student_images_path, attendance_log_path):
        self.student_images_path = student_images_path
        self.attendance_log_path = attendance_log_path
        self.student_database = {}
        self.marked_today = set()

        # Use YOLO model from the script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        yolo_path = os.path.join(script_dir, 'yolov8n.pt')
        self.yolo_model = YOLO(yolo_path)

        self._load_student_database()
        self._initialize_attendance_log()

    def _load_student_database(self):
        image_files = glob.glob(os.path.join(self.student_images_path, '*.jpg')) + \
                      glob.glob(os.path.join(self.student_images_path, '*.png'))

        print("Loading student database...")
        for img_path in image_files:
            filename = os.path.basename(img_path)
            name_roll = os.path.splitext(filename)[0]

            try:
                # Handle format: "Name - Roll" (e.g., "Faizan - 03")
                if ' - ' in name_roll:
                    parts = name_roll.rsplit(' - ', 1)
                    name = parts[0].strip()
                    roll_no = parts[1].strip()
                elif '-' in name_roll:
                    # Handle format: "Name- Roll" or "Name-Roll"
                    parts = name_roll.rsplit('-', 1)
                    name = parts[0].strip()
                    roll_no = parts[1].strip()
                else:
                    # Fallback for other formats
                    parts = name_roll.rsplit('_', 1)
                    name = parts[0].replace('_', ' ')
                    roll_no = parts[1] if len(parts) > 1 else name_roll
            except:
                name = name_roll
                roll_no = name_roll

            self.student_database[roll_no] = {
                'name': name,
                'image_path': img_path
            }
            print(f"Loaded: {name} ({roll_no})")

        print(f"\nTotal students loaded: {len(self.student_database)}\n")

    def _initialize_attendance_log(self):
        os.makedirs(os.path.dirname(self.attendance_log_path), exist_ok=True)
        if not os.path.exists(self.attendance_log_path):
            df = pd.DataFrame(columns=['Name', 'Roll Number', 'Date', 'Time'])
            df.to_excel(self.attendance_log_path, index=False, engine='openpyxl')

    def _mark_attendance(self, name, roll_no):
        if roll_no in self.marked_today:
            return False

        now = datetime.now()
        date = now.strftime('%Y-%m-%d')
        time = now.strftime('%H:%M:%S')

        # Read existing Excel file or create new DataFrame
        try:
            existing_df = pd.read_excel(self.attendance_log_path, engine='openpyxl')
        except FileNotFoundError:
            existing_df = pd.DataFrame(columns=['Name', 'Roll Number', 'Date', 'Time'])

        # Create new row
        new_row = pd.DataFrame([[name, roll_no, date, time]],
                              columns=['Name', 'Roll Number', 'Date', 'Time'])

        # Append new row
        updated_df = pd.concat([existing_df, new_row], ignore_index=True)

        # Save back to Excel
        updated_df.to_excel(self.attendance_log_path, index=False, engine='openpyxl')

        self.marked_today.add(roll_no)
        print(f"✓ Attendance marked: {name} ({roll_no}) at {time}")
        return True

    def _recognize_face(self, face_image):
        if not self.student_database:
            return None, None

        try:
            for roll_no, data in self.student_database.items():
                result = DeepFace.verify(
                    face_image,
                    data['image_path'],
                    model_name='Facenet',
                    enforce_detection=False
                )

                if result['verified'] and result['distance'] < 0.6:
                    return data['name'], roll_no
        except Exception as e:
            pass

        return None, None

    def run_attendance(self, video_source=0):
        cap = cv2.VideoCapture(video_source)

        if not cap.isOpened():
            print("Error: Cannot access camera")
            return

        print("\n=== Attendance System Started ===")
        print("Press 'q' to quit\n")

        frame_count = 0
        processing = False

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            if frame_count % 10 == 0 and not processing:
                processing = True
                results = self.yolo_model(frame, verbose=False)

                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])

                        if conf > 0.5:
                            face_roi = frame[y1:y2, x1:x2]

                            if face_roi.size > 0 and face_roi.shape[0] > 50 and face_roi.shape[1] > 50:
                                try:
                                    name, roll_no = self._recognize_face(face_roi)

                                    if name and roll_no:
                                        color = (0, 255, 0)
                                        label = f"{name} ({roll_no})"
                                        self._mark_attendance(name, roll_no)
                                    else:
                                        color = (0, 0, 255)
                                        label = "Unknown"

                                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                    cv2.putText(frame, label, (x1, y1 - 10),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                                except:
                                    pass

                processing = False

            cv2.imshow('Face Attendance System', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("\n=== Attendance System Stopped ===")


if __name__ == "__main__":
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))

    STUDENT_IMAGES = os.path.join(script_dir, "Students")
    ATTENDANCE_LOG = os.path.join(script_dir, "attendance_logs", "attendance_log.xlsx")

    os.makedirs(STUDENT_IMAGES, exist_ok=True)

    system = FaceAttendanceSystem(STUDENT_IMAGES, ATTENDANCE_LOG)
    system.run_attendance()
