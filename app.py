"""Face recognition with OpenCV's pretrained models: YuNet finds faces, SFace compares them."""
import os
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_SITE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
DETECTOR = "face_detection_yunet/face_detection_yunet_2023mar.onnx"
RECOGNIZER = "face_recognition_sface/face_recognition_sface_2021dec.onnx"
SAME_PERSON = 0.363  # OpenCV's suggested similarity for "same person"


def get_model(address):
    """Return the model file's path, downloading it the first time."""
    path = os.path.join(HERE, os.path.basename(address))
    if not os.path.exists(path):
        print("Downloading", os.path.basename(address), "...")
        urllib.request.urlretrieve(MODEL_SITE + address, path + ".part")
        os.replace(path + ".part", path)
    return path


def read_photo(path):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")  # fix phone rotation
    image.thumbnail((1000, 1000))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


class FaceRecognizer:
    def __init__(self):
        if not hasattr(cv2, "FaceRecognizerSF"):
            raise RuntimeError('This needs OpenCV 4: pip install "opencv-python<5"')
        self.detector = cv2.FaceDetectorYN.create(get_model(DETECTOR), "", (320, 320), 0.8)
        self.model = cv2.FaceRecognizerSF.create(get_model(RECOGNIZER), "")
        self.names, self.features = [], []

    def find_faces(self, image):
        self.detector.setInputSize((image.shape[1], image.shape[0]))
        faces = self.detector.detect(image)[1]
        return [] if faces is None else faces

    def describe(self, image, face):
        """Line the face up, then turn it into 128 numbers."""
        feature = self.model.feature(self.model.alignCrop(image, face))[0]
        return feature / np.linalg.norm(feature)

    def load_photos(self, folder):
        """Learn every face in a folder and return how many were found."""
        os.makedirs(folder, exist_ok=True)
        self.names, self.features = [], []
        for filename in sorted(os.listdir(folder)):
            stem, extension = os.path.splitext(filename)
            if extension.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            image = read_photo(os.path.join(folder, filename))
            faces = self.find_faces(image)
            if len(faces) == 0:  # a tightly cropped photo needs a border
                pad = max(image.shape[:2]) // 4
                image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
                faces = self.find_faces(image)
            if len(faces) == 0:
                print("Skipped, no face found:", filename)
                continue
            # "alex_2" and "alex" are both named alex
            head, _, number = stem.rpartition("_")
            self.names.append(head if head and number.isdigit() else stem)
            biggest = max(faces, key=lambda f: f[2] * f[3])
            self.features.append(self.describe(image, biggest))
        return len(self.names)

    def identify(self, image, face):
        """Return the closest name and a 0-100 match score."""
        similarity = np.array(self.features) @ self.describe(image, face)
        best = int(np.argmax(similarity))
        score = 100.0 / (1.0 + np.exp(-12 * (similarity[best] - SAME_PERSON)))
        return self.names[best], float(score)