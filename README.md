# Gesture Controller Launcher

A modern desktop application built with **CustomTkinter** that provides a unified interface for running gesture control Python scripts with a live camera preview.

## Features

- 🎮 **Script Selector** - Browse and select from available gesture control scripts
- ▶️ **One-Click Run** - Execute scripts with a single button click
- 📷 **Live Camera Preview** - See your camera feed in real-time
- ⏹ **Stop Control** - Stop running scripts anytime
- 🎨 **Modern Dark UI** - Clean, professional interface with CustomTkinter

## Available Scripts

| Script | Description |
|--------|-------------|
| `detect_fingers.py` | 🖐️ Finger Detection - Count raised fingers in real-time |
| `microphone.py` | 🎤 Hand-to-Mouth Mic - Toggle microphone with fist gesture near mouth |
| `scroll.py` | 📜 Scroll Control - Control scrolling with hand gestures (supports ADB) |
| `timeline_moving.py` | 🎬 Timeline Scrubber - Scrub video timelines with pinch gesture (YouTube/Stremio) |

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Required system dependencies:**
   - Python 3.8+
   - Webcam/Camera
   - MediaPipe model files (`hand_landmarker.task`, `face_landmarker.task`) - auto-downloaded on first run

## Usage

1. **Run the launcher:**
   ```bash
   python gesture_launcher.py
   ```

2. **Select a script** from the left panel by clicking on it

3. **Click "▶ Run Selected Script"** to start the gesture controller

4. **Use the camera preview** on the right to position yourself

5. **Press 'q'** in any OpenCV window to quit the running script

6. **Click "⏹ Stop Running Script"** to force-stop if needed

## Controls

- **Camera Toggle** - Enable/disable live preview to save resources
- **Run Button** - Starts the selected script in a subprocess
- **Stop Button** - Terminates the currently running script
- **Script Cards** - Click to select, hover for visual feedback

## Project Structure

```
Gestur Controller/
├── gesture_launcher.py      # Main launcher application
├── requirements.txt         # Python dependencies
├── detect_fingers.py        # Finger counting script
├── microphone.py            # Hand-to-mouth microphone toggle
├── scroll.py                # Scroll control with gestures
├── timeline_moving.py       # Video timeline scrubber
├── hand_landmarker.task     # MediaPipe hand model (auto-download)
├── face_landmarker.task     # MediaPipe face model (auto-download)
└── assets/                  # Images for UI detection
```

## Requirements

- `customtkinter>=5.2.0` - Modern Tkinter UI framework
- `opencv-python>=4.8.0` - Camera capture and image processing
- `Pillow>=10.0.0` - Image handling for Tkinter
- `mediapipe>=0.10.0` - Hand/face landmark detection
- `pyautogui>=0.9.54` - Screen automation (for microphone.py, timeline_moving.py)
- `keyboard>=0.13.5` - Keyboard simulation (for scroll.py)

## Troubleshooting

**Camera not working?**
- Ensure no other app is using the camera
- Check camera permissions in Windows Settings
- Try disabling/enabling the preview toggle

**Script fails to run?**
- Check the status bar for error messages
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- MediaPipe models download automatically on first run

**CustomTkinter not found?**
- The launcher will auto-install it on first run
- Or manually: `pip install customtkinter`

## License

This project is part of the Gesture Controller collection.