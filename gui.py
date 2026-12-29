
import importlib.util
import os
import subprocess
import sys
import time
import tkinter as tk

# Install anything that's missing, so pressing the Run button just works
PACKAGES = {"cv2": "opencv-python<5", "numpy": "numpy",
            "PIL": "pillow"}
missing = [pip for module, pip in PACKAGES.items()
           if importlib.util.find_spec(module) is None]
if missing:
    print("Installing:", ", ".join(missing))
    subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])

import cv2
from PIL import Image, ImageTk

from app import FaceRecognizer

MY_PHOTOS = "raw_dataset"  # put your own photos here
EXAMPLE_FACES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_faces")
NAME_REFRESH = 0.3  # seconds between identifying the same face again
HOLD_FRAMES = 5  # keep a box this long if the face is briefly missed


class FaceRecognitionApp:
    def __init__(self, root, recognizer):
        self.root = root
        self.recognizer = recognizer

        root.title("Facial Recognition")
        root.geometry("700x650")
        root.configure(bg="#2d2d2d")
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.video = tk.Label(root, bg="#1e1e1e", fg="#888888", text="Starting camera...")
        self.video.pack(pady=20)
        self.result = tk.Label(root, font=("Arial", 14, "bold"), fg="#81c784", bg="#2d2d2d")
        self.result.pack(pady=10)

        self.tracks = []  # the faces currently being followed
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if self.cap.isOpened():
            self.update_frame()
        else:
            self.result.configure(text="Could not open camera", fg="#e57373")

    def track_faces(self, frame):
        now = time.monotonic()
        previous, self.tracks = self.tracks, []
        for found in self.recognizer.find_faces(frame):
            x, y, w, h = (int(v) for v in found[:4])
            # Is this a face we were already following?
            face = next((t for t in previous
                         if abs(t["box"][0] + t["box"][2] / 2 - x - w / 2) < w
                         and abs(t["box"][1] + t["box"][3] / 2 - y - h / 2) < h), None)
            if face:
                previous.remove(face)
            else:
                face = {"label": "", "checked": 0}
            face.update(box=(x, y, w, h), missed=0)

            # Identifying is the slow part, so don't do it on every frame
            if now - face["checked"] > NAME_REFRESH:
                face["checked"] = now
                try:
                    name, score = self.recognizer.identify(frame, found)
                    face["label"] = f"{name} ({score:.1f}%)"
                except Exception as e:
                    print("Scan error:", e)
                    face["label"] = "Error (see terminal)"
            self.tracks.append(face)

        for face in previous:
            face["missed"] += 1
            if face["missed"] <= HOLD_FRAMES:
                self.tracks.append(face)

    def update_frame(self):
        ok, frame = self.cap.read()
        if ok:
            if frame.shape[1] > 640:
                frame = cv2.resize(frame, (640, frame.shape[0] * 640 // frame.shape[1]))
            self.track_faces(frame)
            status = "Scanning..."
            for face in self.tracks:
                x, y, w, h = face["box"]
                status = face["label"]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, status, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            image.thumbnail((640, 480))
            self.photo = ImageTk.PhotoImage(image)
            self.video.configure(image=self.photo, text="")
            self.result.configure(text=status)

        self.root.after(10, self.update_frame)

    def close(self):
        self.cap.release()
        self.root.destroy()


def main():
    # Work in the program's own folder, however it was started
    program = sys.executable if getattr(sys, "frozen", False) else __file__
    os.chdir(os.path.dirname(os.path.abspath(program)))

    print("Loading faces...")
    recognizer = FaceRecognizer()
    if recognizer.load_photos(MY_PHOTOS):
        note = "Using your photos"
    elif recognizer.load_photos(EXAMPLE_FACES):
        note = f"EXAMPLE MODE: add photos to {MY_PHOTOS}, then restart"
    else:
        sys.exit(f"No faces found. Add photos to '{MY_PHOTOS}'.")

    window = tk.Tk()
    FaceRecognitionApp(window, recognizer)
    tk.Label(window, text=note, fg="#ffb74d", bg="#2d2d2d").pack()
    window.mainloop()


if __name__ == "__main__":
    main()