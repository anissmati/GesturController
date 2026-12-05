"""
Gesture Controller Launcher - Modern UI using CustomTkinter
Allows selecting and running gesture control Python scripts with camera preview.
"""

import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import subprocess
import threading
import os
import sys
from pathlib import Path
from PIL import Image, ImageTk
import time


# Set appearance mode and color theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class GestureLauncher(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Window configuration
        self.title("Gesture Controller Launcher")
        self.geometry("1200x800")
        self.minsize(1000, 700)

        # Project directory (parent folder)
        self.project_dir = Path(__file__).parent
        self.python_files = self._discover_python_files()

        # Camera variables
        self.camera_running = False
        self.camera_thread = None
        self.cap = None
        self.current_process = None

        # UI setup
        self._setup_ui()
        self._start_camera_preview()

    def _discover_python_files(self):
        """Discover Python files in the project directory (excluding venv and launcher itself)."""
        files = []
        exclude = {'gesture_launcher.py', '__pycache__', '.venv', 'venv', 'env'}

        for file in self.project_dir.glob("*.py"):
            if file.name not in exclude and not file.name.startswith('.'):
                files.append(file)

        return sorted(files, key=lambda x: x.name.lower())

    def _setup_ui(self):
        """Setup the main UI layout."""
        # Configure grid
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        # Left panel - File selection and controls
        self._create_left_panel()

        # Right panel - Camera preview
        self._create_right_panel()

    def _create_left_panel(self):
        """Create the left panel with file list and controls."""
        left_frame = ctk.CTkFrame(self, corner_radius=15)
        left_frame.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")
        left_frame.grid_columnconfigure(0, weight=1)
        left_frame.grid_rowconfigure(1, weight=1)

        # Header section
        header_frame = ctk.CTkFrame(left_frame, fg_color="transparent")
        header_frame.grid(row=0, column=0, padx=20, pady=20, sticky="ew")
        header_frame.grid_columnconfigure(0, weight=1)

        title_label = ctk.CTkLabel(
            header_frame,
            text="🎮 Gesture Controller Launcher",
            font=ctk.CTkFont(size=24, weight="bold")
        )
        title_label.grid(row=0, column=0, pady=(0, 5))

        subtitle_label = ctk.CTkLabel(
            header_frame,
            text="Select a gesture control script to run",
            font=ctk.CTkFont(size=14),
            text_color="gray70"
        )
        subtitle_label.grid(row=1, column=0, pady=(0, 15))

        # Run button (top)
        self.run_button = ctk.CTkButton(
            header_frame,
            text="▶ Run Selected Script",
            font=ctk.CTkFont(size=16, weight="bold"),
            height=50,
            corner_radius=10,
            fg_color="#2E8B57",
            hover_color="#3CB371",
            command=self._run_selected_script
        )
        self.run_button.grid(row=2, column=0, sticky="ew", pady=(0, 10))

        # Stop button
        self.stop_button = ctk.CTkButton(
            header_frame,
            text="⏹ Stop Running Script",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=40,
            corner_radius=10,
            fg_color="#DC143C",
            hover_color="#FF4444",
            command=self._stop_script,
            state="disabled"
        )
        self.stop_button.grid(row=3, column=0, sticky="ew")

        # File list section
        list_frame = ctk.CTkFrame(left_frame, corner_radius=10)
        list_frame.grid(row=1, column=0, padx=20, pady=(0, 20), sticky="nsew")
        list_frame.grid_columnconfigure(0, weight=1)
        list_frame.grid_rowconfigure(1, weight=1)

        list_title = ctk.CTkLabel(
            list_frame,
            text="Available Scripts",
            font=ctk.CTkFont(size=16, weight="bold")
        )
        list_title.grid(row=0, column=0, padx=15, pady=15, sticky="w")

        # Scrollable frame for script cards
        self.script_scroll = ctk.CTkScrollableFrame(list_frame, corner_radius=8)
        self.script_scroll.grid(row=1, column=0, padx=10, pady=(0, 10), sticky="nsew")
        self.script_scroll.grid_columnconfigure(0, weight=1)

        self._populate_script_list()

        # Status section
        status_frame = ctk.CTkFrame(left_frame, corner_radius=10)
        status_frame.grid(row=2, column=0, padx=20, pady=(0, 20), sticky="ew")
        status_frame.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(
            status_frame,
            text="● Ready - Select a script and click Run",
            font=ctk.CTkFont(size=13),
            text_color="gray70"
        )
        self.status_label.grid(row=0, column=0, padx=15, pady=12, sticky="w")

        # Selected script info
        self.selected_script_label = ctk.CTkLabel(
            status_frame,
            text="No script selected",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#2E8B57"
        )
        self.selected_script_label.grid(row=1, column=0, padx=15, pady=(0, 12), sticky="w")

    def _create_right_panel(self):
        """Create the right panel with camera preview."""
        right_frame = ctk.CTkFrame(self, corner_radius=15)
        right_frame.grid(row=0, column=1, padx=(0, 20), pady=20, sticky="nsew")
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_rowconfigure(1, weight=1)

        # Camera header
        cam_header = ctk.CTkFrame(right_frame, fg_color="transparent")
        cam_header.grid(row=0, column=0, padx=20, pady=20, sticky="ew")
        cam_header.grid_columnconfigure(0, weight=1)

        cam_title = ctk.CTkLabel(
            cam_header,
            text="📷 Camera Preview",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        cam_title.grid(row=0, column=0, sticky="w")

        # Camera controls
        cam_controls = ctk.CTkFrame(cam_header, fg_color="transparent")
        cam_controls.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        cam_controls.grid_columnconfigure((0, 1, 2), weight=1)

        self.camera_status = ctk.CTkLabel(
            cam_controls,
            text="● Camera: Starting...",
            font=ctk.CTkFont(size=12),
            text_color="orange"
        )
        self.camera_status.grid(row=0, column=0, sticky="w")

        self.camera_toggle = ctk.CTkSwitch(
            cam_controls,
            text="Enable Preview",
            font=ctk.CTkFont(size=12),
            command=self._toggle_camera_preview,
            progress_color="#2E8B57"
        )
        self.camera_toggle.grid(row=0, column=1)
        self.camera_toggle.select()

        # Camera preview area
        self.camera_frame = ctk.CTkFrame(right_frame, corner_radius=10, fg_color="#1a1a1a")
        self.camera_frame.grid(row=1, column=0, padx=20, pady=(0, 20), sticky="nsew")
        self.camera_frame.grid_columnconfigure(0, weight=1)
        self.camera_frame.grid_rowconfigure(0, weight=1)

        # Video label for displaying camera feed
        self.video_label = ctk.CTkLabel(
            self.camera_frame,
            text="Camera preview will appear here\n\nWaiting for camera...",
            font=ctk.CTkFont(size=16),
            text_color="gray60"
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)

        # Info panel at bottom
        info_frame = ctk.CTkFrame(right_frame, corner_radius=10)
        info_frame.grid(row=2, column=0, padx=20, pady=(0, 20), sticky="ew")
        info_frame.grid_columnconfigure(0, weight=1)

        info_text = (
            "💡 Tips:\n"
            "• Press 'q' in the camera window to quit the running script\n"
            "• Make sure your camera is connected and not in use by other apps\n"
            "• Scripts use MediaPipe for hand/face landmark detection"
        )
        info_label = ctk.CTkLabel(
            info_frame,
            text=info_text,
            font=ctk.CTkFont(size=12),
            text_color="gray60",
            justify="left"
        )
        info_label.grid(row=0, column=0, padx=15, pady=15, sticky="w")

    def _populate_script_list(self):
        """Populate the script list with cards for each Python file."""
        script_descriptions = {
            "detect_fingers.py": "🖐️ Finger Detection - Count raised fingers in real-time",
            "microphone.py": "🎤 Hand-to-Mouth Mic - Toggle microphone with fist gesture near mouth",
            "scroll.py": "📜 Scroll Control - Control scrolling with hand gestures (supports ADB)",
            "timeline_moving.py": "🎬 Timeline Scrubber - Scrub video timelines with pinch gesture (YouTube/Stremio)"
        }

        for i, script_file in enumerate(self.python_files):
            desc = script_descriptions.get(script_file.name, f"📄 {script_file.name}")

            # Create card frame
            card = ctk.CTkFrame(self.script_scroll, corner_radius=10, border_width=2)
            card.grid(row=i, column=0, padx=10, pady=8, sticky="ew")
            card.grid_columnconfigure(0, weight=1)

            # Make card clickable
            card.bind("<Button-1>", lambda e, f=script_file: self._select_script(f))

            # Script name
            name_label = ctk.CTkLabel(
                card,
                text=script_file.name,
                font=ctk.CTkFont(size=14, weight="bold"),
                anchor="w"
            )
            name_label.grid(row=0, column=0, padx=15, pady=(12, 2), sticky="ew")
            name_label.bind("<Button-1>", lambda e, f=script_file: self._select_script(f))

            # Description
            desc_label = ctk.CTkLabel(
                card,
                text=desc,
                font=ctk.CTkFont(size=12),
                text_color="gray70",
                anchor="w"
            )
            desc_label.grid(row=1, column=0, padx=15, pady=(0, 12), sticky="ew")
            desc_label.bind("<Button-1>", lambda e, f=script_file: self._select_script(f))

            # Store reference for selection highlighting
            card.script_file = script_file
            card.configure(border_color="gray30")

            # Bind hover effects
            card.bind("<Enter>", lambda e, c=card: self._on_card_hover(c, True))
            card.bind("<Leave>", lambda e, c=card: self._on_card_hover(c, False))
            name_label.bind("<Enter>", lambda e, c=card: self._on_card_hover(c, True))
            name_label.bind("<Leave>", lambda e, c=card: self._on_card_hover(c, False))
            desc_label.bind("<Enter>", lambda e, c=card: self._on_card_hover(c, True))
            desc_label.bind("<Leave>", lambda e, c=card: self._on_card_hover(c, False))

        self.selected_card = None
        self.selected_script = None

    def _on_card_hover(self, card, entering):
        """Handle card hover effects."""
        if card != self.selected_card:
            if entering:
                card.configure(border_color="#2E8B57", fg_color="#2a2a2a")
            else:
                card.configure(border_color="gray30", fg_color=ctk.ThemeManager.theme["CTkFrame"]["fg_color"])

    def _select_script(self, script_file):
        """Select a script from the list."""
        # Update previous selection
        if self.selected_card:
            self.selected_card.configure(
                border_color="gray30",
                fg_color=ctk.ThemeManager.theme["CTkFrame"]["fg_color"]
            )

        # Find and update new selection
        for widget in self.script_scroll.winfo_children():
            if hasattr(widget, 'script_file') and widget.script_file == script_file:
                widget.configure(border_color="#2E8B57", fg_color="#1a3a2a")
                self.selected_card = widget
                break

        self.selected_script = script_file
        self.selected_script_label.configure(text=f"Selected: {script_file.name}")
        self.status_label.configure(text="● Ready to run - Click 'Run Selected Script'")
        self.run_button.configure(state="normal")

    def _run_selected_script(self):
        """Run the selected Python script."""
        if not self.selected_script:
            messagebox.showwarning("No Selection", "Please select a script first.")
            return

        # Check if script exists
        if not self.selected_script.exists():
            messagebox.showerror("Error", f"Script not found: {self.selected_script.name}")
            return

        # Update UI
        self.run_button.configure(state="disabled", text="⏳ Running...")
        self.stop_button.configure(state="normal")
        self.status_label.configure(text=f"● Running: {self.selected_script.name}", text_color="#2E8B57")
        self.selected_script_label.configure(text=f"Running: {self.selected_script.name}")

        # Run script in separate thread
        self.script_thread = threading.Thread(target=self._execute_script, daemon=True)
        self.script_thread.start()

    def _execute_script(self):
        """Execute the selected Python script."""
        try:
            # Use the same python executable
            python_exe = sys.executable
            script_path = str(self.selected_script)

            print(f"[Launcher] Starting script: {script_path}")
            print(f"[Launcher] Working directory: {self.project_dir}")
            print(f"[Launcher] Python executable: {python_exe}")

            # On Windows, use CREATE_NEW_CONSOLE to allow GUI windows to appear
            # Capture stderr to a file for debugging
            creation_flags = 0
            if sys.platform == "win32":
                creation_flags = subprocess.CREATE_NEW_CONSOLE

            # Run with working directory as project root
            # Capture stderr to debug file
            debug_log = self.project_dir / "launcher_debug.log"
            with open(debug_log, "w") as f:
                f.write(f"Starting {script_path}\n")
                f.write(f"Working dir: {self.project_dir}\n")
                f.write(f"Python: {python_exe}\n")
                f.write("---\n")

            self.current_process = subprocess.Popen(
                [python_exe, script_path],
                cwd=str(self.project_dir),
                creationflags=creation_flags,
                stderr=open(debug_log, "a"),
                stdout=open(debug_log, "a"),
                # Don't pipe stdout/stderr - let them go to console for GUI apps
            )

            print(f"[Launcher] Process started with PID: {self.current_process.pid}")
            print(f"[Launcher] Debug log: {debug_log}")

            # Wait for process to complete in background thread
            def wait_for_process():
                returncode = self.current_process.wait()
                print(f"[Launcher] Process finished with return code: {returncode}")

                # Read debug log
                try:
                    with open(debug_log, "r") as f:
                        log_content = f.read()
                    print(f"[Launcher] Debug log:\n{log_content}")
                except:
                    pass

                self.after(0, self._on_script_finished, returncode, "", "")

            threading.Thread(target=wait_for_process, daemon=True).start()

        except Exception as e:
            print(f"[Launcher] Error: {e}")
            self.after(0, self._on_script_error, str(e))

    def _on_script_finished(self, returncode, stdout, stderr):
        """Handle script completion."""
        self.run_button.configure(state="normal", text="▶ Run Selected Script")
        self.stop_button.configure(state="disabled")

        if returncode == 0:
            self.status_label.configure(text="● Script completed successfully", text_color="#2E8B57")
        else:
            self.status_label.configure(text=f"● Script exited with code {returncode}", text_color="#FF4444")
            if stderr:
                print(f"Script stderr: {stderr}")

        self.current_process = None

    def _on_script_error(self, error):
        """Handle script execution error."""
        self.run_button.configure(state="normal", text="▶ Run Selected Script")
        self.stop_button.configure(state="disabled")
        self.status_label.configure(text=f"● Error: {error}", text_color="#FF4444")
        messagebox.showerror("Execution Error", f"Failed to run script:\n{error}")
        self.current_process = None

    def _stop_script(self):
        """Stop the currently running script."""
        if self.current_process:
            self.current_process.terminate()
            self.current_process = None
            self.run_button.configure(state="normal", text="▶ Run Selected Script")
            self.stop_button.configure(state="disabled")
            self.status_label.configure(text="● Script stopped by user", text_color="orange")

    def _start_camera_preview(self):
        """Start the camera preview thread."""
        self.camera_running = True
        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.camera_thread.start()

    def _camera_loop(self):
        """Camera capture loop running in background thread."""
        self.cap = cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.after(0, lambda: self.camera_status.configure(
                text="● Camera: Not available", text_color="red"
            ))
            self.after(0, lambda: self.video_label.configure(
                text="Camera not found or in use by another application"
            ))
            return

        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        self.after(0, lambda: self.camera_status.configure(
            text="● Camera: Active", text_color="#2E8B57"
        ))

        while self.camera_running:
            if self.camera_toggle.get() == 0:
                time.sleep(0.1)
                continue

            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.03)
                continue

            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Convert to PIL Image
            pil_image = Image.fromarray(frame_rgb)

            # Resize to fit the label while maintaining aspect ratio
            label_width = self.video_label.winfo_width()
            label_height = self.video_label.winfo_height()

            if label_width > 100 and label_height > 100:
                pil_image.thumbnail((label_width - 20, label_height - 20), Image.Resampling.LANCZOS)

            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(pil_image)

            # Update UI on main thread
            self.after(0, self._update_video_label, photo)

            # Control frame rate (~30 FPS)
            time.sleep(0.033)

    def _update_video_label(self, photo):
        """Update the video label with new frame."""
        if self.camera_running and self.camera_toggle.get() == 1:
            self.video_label.configure(image=photo, text="")
            self.video_label.image = photo  # Keep reference

    def _toggle_camera_preview(self):
        """Toggle camera preview on/off."""
        if self.camera_toggle.get() == 1:
            self.camera_status.configure(text="● Camera: Active", text_color="#2E8B57")
            self.video_label.configure(text="")
        else:
            self.camera_status.configure(text="● Camera: Paused", text_color="orange")
            self.video_label.configure(
                image="",
                text="Camera preview paused\n\nEnable preview to see camera feed"
            )

    def on_closing(self):
        """Handle window closing."""
        self.camera_running = False

        if self.current_process:
            self.current_process.terminate()

        if self.cap:
            self.cap.release()

        cv2.destroyAllWindows()
        self.destroy()


def main():
    # Check for CustomTkinter
    try:
        import customtkinter
    except ImportError:
        print("CustomTkinter not installed. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "customtkinter"])
        import customtkinter

    app = GestureLauncher()
    app.protocol("WM_DELETE_WINDOW", app.on_closing)
    app.mainloop()


if __name__ == "__main__":
    main()