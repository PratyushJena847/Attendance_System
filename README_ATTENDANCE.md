# Face Recognition Attendance System

An automated attendance system using face recognition with entry/exit tracking and time threshold monitoring.

## Features

- **Real-time Face Recognition**: Uses trained CNN model to recognize registered persons
- **IP Camera Integration**: Connects to IP camera for live video feed
- **Entry/Exit Tracking**: 
  - First recognition registers as entry
  - Second recognition (after 480 minutes) registers as exit
- **Time Threshold**: 480-minute (8-hour) threshold between entry and exit
- **CSV Data Storage**: Attendance records saved to `attendance_records.csv`
- **GUI Interface**: Start/Stop controls with live video display and attendance log

## Requirements

### Python Libraries
```
tkinter
opencv-python (cv2)
numpy
pickle
keras/tensorflow
scikit-learn
PIL (Pillow)
pandas
```

### Install Dependencies
```bash
pip install opencv-python numpy keras tensorflow scikit-learn Pillow pandas
```

## Configuration

Edit the following variables in `attendance_system.py`:

```python
self.ip_camera_url = "http://192.168.29.236:8080/shot.jpg"  # Your IP camera URL
self.threshold_minutes = 480  # Time threshold in minutes
self.csv_file = "attendance_records.csv"  # Output CSV file
```

## Usage

## Adding New Persons

1.To add new persons to the system:

* Use the existing `data_collect.ipynb` to collect face images
* Run `consolidate_data.ipynb` to prepare the training data
* Train the model using `Face_Detection (1).ipynb`
4. Restart the attendance system

2. **Ensure all required files are present:**
   - `final_model.h5` - Trained face recognition model
   - `haarcascade_frontalface_default.xml` - Haar Cascade classifier
   - `data/labels.p` - Label encoder for person names
   - `attendance_system.py` - Main application

2. **Run the application:**
   ```bash
   python attendance_system.py
   ```

3. **Using the GUI:**
   - Click **"Start System"** to begin face recognition
   - Live camera feed will appear in the video window
   - Recognized faces will be displayed with name and confidence
   - Entry times are registered on first recognition
   - Exit times are registered after 480-minute threshold
   - Click **"Stop System"** to stop the camera

## Attendance Logic

### Entry Registration
- When a person is recognized for the first time
- Records entry timestamp
- Shows "Pending" for exit time in the log

### Exit Registration
- When the same person is recognized again
- Only if 480 minutes (8 hours) have passed since entry
- Records exit timestamp and calculates duration
- Saves complete record to CSV file

### Cooldown Period
- 30-second cooldown between recognitions to prevent duplicate entries
- Ensures one person isn't registered multiple times rapidly

## CSV Output Format

The `attendance_records.csv` file contains:

| Column | Description | Format |
|--------|-------------|--------|
| person_name | Name of recognized person | String |
| entry_time | Entry timestamp | YYYY-MM-DD HH:MM:SS |
| exit_time | Exit timestamp | YYYY-MM-DD HH:MM:SS |
| duration_minutes | Time between entry and exit | Decimal (minutes) |

## Troubleshooting

### Camera Connection Issues
- Verify IP camera URL is correct
- Check network connectivity to camera
- Ensure camera is accessible from your network

### Model Loading Errors
- Ensure `final_model.h5` exists in the same directory
- Verify Keras/TensorFlow is properly installed
- Check model compatibility with your TensorFlow version

### Recognition Not Working
- Ensure face is clearly visible in camera
- Check lighting conditions
- Verify person is registered in the training data
- Adjust confidence threshold (currently 0.7) in code if needed

### GUI Not Responding
- The camera runs in a separate thread to prevent GUI freezing
- If issues occur, click "Stop System" and restart
- Check console for error messages

## Adding New Persons

To add new persons to the system:

1. Use the existing `data_collect.ipynb` to collect face images
2. Run `consolidate_data.ipynb` to prepare the training data
3. Retrain the model using `Face_Detection (1).ipynb`
4. Replace `final_model.h5` and `data/labels.p` with new versions
5. Restart the attendance system

## System Requirements

- Python 3.7+
- Windows/Linux/MacOS
- IP camera or webcam
- Minimum 4GB RAM recommended
- GPU optional (for faster model inference)

## Security Considerations

- Keep the IP camera URL secure
- Restrict access to attendance records
- Regular backup of CSV files
- Consider adding authentication for GUI access
