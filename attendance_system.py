import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
import pickle
import urllib.request
from datetime import datetime, timedelta
import csv
import os
from PIL import Image, ImageTk
import threading

class AttendanceSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition Attendance System")
        self.root.geometry("1200x800")
        
        # Configuration
        self.ip_camera_url = "http://10.192.35.82:8080/shot.jpg"
        self.threshold_minutes = 1
        self.csv_file = "attendance_records.csv"
        self.model_path = "final_model.h5"
        self.label_encoder_path = "data/labels.p"
        self.haar_cascade_path = "haarcascade_frontalface_default.xml"
        
        # State variables
        self.running = False
        self.camera_thread = None
        self.attendance_data = {}  # {person_name: {'entry_time': datetime, 'last_seen': datetime}}
        self.recognition_cooldown = {}  # {person_name: datetime}
        self.cooldown_seconds = 30  # Prevent duplicate recognitions within 30 seconds
        
        # Load model and resources
        self.load_resources()
        
        # Create GUI
        self.create_gui()
        
    def load_resources(self):
        try:
            # Load the trained model
            from keras.models import load_model
            self.model = load_model(self.model_path)
            print("Model loaded successfully")
            
            # Load label encoder
            with open(self.label_encoder_path, 'rb') as f:
                self.labels = pickle.load(f)
            
            # Create label encoder for inverse transform
            from sklearn.preprocessing import LabelEncoder
            self.le = LabelEncoder()
            self.le.fit(self.labels)
            
            # Load Haar Cascade
            self.face_cascade = cv2.CascadeClassifier(self.haar_cascade_path)
            print("Resources loaded successfully")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load resources: {str(e)}")
            print(f"Error loading resources: {e}")
    
    def create_gui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self.start_button = ttk.Button(control_frame, text="Start System", command=self.start_system)
        self.start_button.grid(row=0, column=0, padx=5)
        
        self.stop_button = ttk.Button(control_frame, text="Stop System", command=self.stop_system, state=tk.DISABLED)
        self.stop_button.grid(row=0, column=1, padx=5)
        
        self.status_label = ttk.Label(control_frame, text="Status: Stopped", foreground="red")
        self.status_label.grid(row=0, column=2, padx=20)
        
        # Video display
        video_frame = ttk.LabelFrame(main_frame, text="Live Camera Feed", padding="10")
        video_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        
        self.video_label = ttk.Label(video_frame)
        self.video_label.grid(row=0, column=0)
        
        # Recognition info
        info_frame = ttk.LabelFrame(main_frame, text="Recognition Info", padding="10")
        info_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5, padx=5)
        
        self.recognition_label = ttk.Label(info_frame, text="No face detected", font=("Arial", 14))
        self.recognition_label.grid(row=0, column=0, pady=10)
        
        self.time_label = ttk.Label(info_frame, text="", font=("Arial", 10))
        self.time_label.grid(row=1, column=0, pady=5)
        
        # Attendance log
        log_frame = ttk.LabelFrame(main_frame, text="Today's Attendance Log", padding="10")
        log_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=5)
        
        # Create treeview for attendance log
        columns = ("Person", "Entry Time", "Exit Time", "Duration (min)")
        self.tree = ttk.Treeview(log_frame, columns=columns, show="headings")
        
        self.tree.heading("Person", text="Person Name")
        self.tree.heading("Entry Time", text="Entry Time")
        self.tree.heading("Exit Time", text="Exit Time")
        self.tree.heading("Duration (min)", text="Duration (min)")
        
        self.tree.column("Person", width=150)
        self.tree.column("Entry Time", width=180)
        self.tree.column("Exit Time", width=180)
        self.tree.column("Duration (min)", width=120)
        
        self.tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Scrollbar for treeview
        scrollbar = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.tree.yview)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.tree.configure(yscrollcommand=scrollbar.set)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Initialize CSV file
        self.initialize_csv()
        
    def initialize_csv(self):
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["person_name", "entry_time", "exit_time", "duration_minutes"])
    
    def preprocessing(self, img):
        img = cv2.equalizeHist(img)
        img = cv2.resize(img, (100, 100))
        img = img.reshape(1, 100, 100, 1)
        img = img / 255.0
        return img
    
    def recognize_face(self, face_img):
        try:
            processed = self.preprocessing(face_img)
            prediction = self.model.predict(processed, verbose=0)
            predicted_class = np.argmax(prediction)
            confidence = np.max(prediction)
            
            if confidence > 0.7:  # Confidence threshold
                person_name = self.le.inverse_transform([predicted_class])[0]
                return person_name, confidence
            return None, confidence
        except Exception as e:
            print(f"Recognition error: {e}")
            return None, 0
    
    def check_cooldown(self, person_name):
        if person_name in self.recognition_cooldown:
            elapsed = datetime.now() - self.recognition_cooldown[person_name]
            if elapsed.total_seconds() < self.cooldown_seconds:
                return True
        return False
    
    def update_cooldown(self, person_name):
        self.recognition_cooldown[person_name] = datetime.now()
    
    def process_attendance(self, person_name):
        current_time = datetime.now()
        
        # Check cooldown
        if self.check_cooldown(person_name):
            return
        
        self.update_cooldown(person_name)
        
        if person_name not in self.attendance_data:
            # First recognition - Register entry
            self.attendance_data[person_name] = {
                'entry_time': current_time,
                'last_seen': current_time
            }
            self.log_to_gui(person_name, "ENTRY", current_time)
            print(f"Entry registered for {person_name} at {current_time}")
        else:
            # Check if threshold has passed
            entry_time = self.attendance_data[person_name]['entry_time']
            elapsed = current_time - entry_time
            
            if elapsed.total_seconds() >= self.threshold_minutes * 60:
                # Threshold passed - Register exit
                duration_minutes = elapsed.total_seconds() / 60
                self.save_to_csv(person_name, entry_time, current_time, duration_minutes)
                self.log_to_gui(person_name, "EXIT", current_time, duration_minutes)
                print(f"Exit registered for {person_name} at {current_time}, Duration: {duration_minutes:.2f} minutes")
                # Remove from tracking to allow new entry
                del self.attendance_data[person_name]
            else:
                # Update last seen but don't register exit yet
                self.attendance_data[person_name]['last_seen'] = current_time
                remaining = self.threshold_minutes * 60 - elapsed.total_seconds()
                self.log_to_gui(person_name, "WAITING", current_time, remaining/60)
    
    def save_to_csv(self, person_name, entry_time, exit_time, duration_minutes):
        try:
            with open(self.csv_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    person_name,
                    entry_time.strftime("%Y-%m-%d %H:%M:%S"),
                    exit_time.strftime("%Y-%m-%d %H:%M:%S"),
                    f"{duration_minutes:.2f}"
                ])
        except Exception as e:
            print(f"Error saving to CSV: {e}")
    
    def log_to_gui(self, person_name, status, time, duration=None):
        current_time_str = time.strftime("%H:%M:%S")
        
        if status == "ENTRY":
            self.recognition_label.config(text=f"Recognized: {person_name}", foreground="green")
            self.time_label.config(text=f"Entry: {current_time_str}")
            self.tree.insert("", 0, values=(person_name, current_time_str, "Pending", "-"))
        elif status == "EXIT":
            self.recognition_label.config(text=f"Recognized: {person_name}", foreground="blue")
            self.time_label.config(text=f"Exit: {current_time_str}")
            # Update the pending entry
            for item in self.tree.get_children():
                if self.tree.item(item)["values"][0] == person_name and self.tree.item(item)["values"][2] == "Pending":
                    self.tree.item(item, values=(person_name, self.tree.item(item)["values"][1], current_time_str, f"{duration:.2f}"))
                    break
        elif status == "WAITING":
            self.recognition_label.config(text=f"Recognized: {person_name}", foreground="orange")
            self.time_label.config(text=f"Waiting for threshold: {duration:.0f} min remaining")
    
    def start_system(self):
        if not self.running:
            self.running = True
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.status_label.config(text="Status: Running", foreground="green")
            
            # Start camera thread
            self.camera_thread = threading.Thread(target=self.run_camera, daemon=True)
            self.camera_thread.start()
    
    def stop_system(self):
        if self.running:
            self.running = False
            self.start_button.config(state=tk.NORMAL)
            self.stop_button.config(state=tk.DISABLED)
            self.status_label.config(text="Status: Stopped", foreground="red")
            self.recognition_label.config(text="System stopped")
            self.time_label.config(text="")
    
    def run_camera(self):
        while self.running:
            try:
                # Fetch frame from IP camera
                image_from_url = urllib.request.urlopen(self.ip_camera_url, timeout=5)
                frame = np.array(bytearray(image_from_url.read()), np.uint8)
                frame = cv2.imdecode(frame, -1)
                
                if frame is not None:
                    # Detect faces
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
                    
                    person_detected = None
                    
                    for (x, y, w, h) in faces:
                        # Draw rectangle around face
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                        
                        # Extract face for recognition
                        face_img = gray[y:y+h, x:x+w]
                        
                        # Recognize face
                        person_name, confidence = self.recognize_face(face_img)
                        
                        if person_name:
                            person_detected = person_name
                            # Display name on frame
                            cv2.putText(frame, f"{person_name} ({confidence:.2f})", 
                                      (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                                      0.9, (0, 255, 0), 2)
                            
                            # Process attendance
                            self.process_attendance(person_name)
                            break  # Only process first detected face
                    
                    if not person_detected:
                        self.root.after(0, lambda: self.recognition_label.config(text="No face detected", foreground="gray"))
                    
                    # Convert frame for GUI display
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_pil = Image.fromarray(frame_rgb)
                    frame_pil = frame_pil.resize((640, 480))
                    frame_tk = ImageTk.PhotoImage(frame_pil)
                    
                    # Update GUI in main thread
                    self.root.after(0, lambda img=frame_tk: self.video_label.config(image=img))
                    self.root.after(0, lambda img=frame_tk: setattr(self.video_label, 'image', img))
                
            except Exception as e:
                print(f"Camera error: {e}")
                self.root.after(0, lambda: self.recognition_label.config(text="Camera error", foreground="red"))
            
            # Small delay to prevent excessive CPU usage
            cv2.waitKey(30)
        
        cv2.destroyAllWindows()

def main():
    root = tk.Tk()
    app = AttendanceSystem(root)
    root.mainloop()

if __name__ == "__main__":
    main()
