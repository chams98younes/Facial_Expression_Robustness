import argparse
import json
import time
import urllib.request
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import numpy as np

# ==========================================
# 1. SETTINGS
# ==========================================

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE if (HERE / "models").exists() else HERE.parent
MODELS_DIR = PROJECT_DIR / "models"

FACE_MARGIN = 0.12        # enlarge the detected box by 12 % on each side before cropping
SMOOTHING_WINDOW = 7      # number of recent predictions used for the majority vote
MAX_MISSED = 5            # a track is dropped after this many detections without a match
MIN_FACE_SIZE = 60        # ignore faces smaller than this (pixels)
DETECT_EVERY = 2          # run detection + prediction every N frames

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
YUNET_FILE = MODELS_DIR / "face_detection_yunet_2023mar.onnx"

DEFAULT_CLASS_NAMES = ["Surprise", "Fear", "Disgust", "Happiness", "Sadness", "Anger", "Neutral"]

# Colors (BGR)
BLUE = (255, 170, 80)
PURPLE = (200, 100, 220)
WHITE = (245, 245, 245)
NAVY = (25, 20, 35)
CYAN = (255, 220, 100)
GRAY = (130, 130, 145)


# ==========================================
# 2. MODEL, CONFIGURATION AND FEATURES
# ==========================================

def load_config(models_dir=MODELS_DIR):
    config = {"model_type": "sklearn", "weights_file": "svm_model.pkl", "model_name": "SVM",
              "use_clahe": False, "clahe_clip": 2.0, "clahe_tile": [8, 8],
              "class_names": DEFAULT_CLASS_NAMES}
    for name in ("svm_config.json", "app_config.json"):   # app_config.json wins if both exist
        path = models_dir / name
        if path.exists():
            config.update(json.loads(path.read_text(encoding="utf-8")))
    return config


# Must match the notebook (Section 4): winSize, blockSize, blockStride, cellSize, nbins
HOG = cv2.HOGDescriptor((100, 100), (20, 20), (10, 10), (10, 10), 9)


def expand_box(x, y, w, h, frame_shape, margin=FACE_MARGIN):
    """Enlarge a box by `margin` on each side and keep it inside the frame."""
    height, width = frame_shape[:2]
    dx, dy = int(w * margin), int(h * margin)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(width, x + w + dx), min(height, y + h + dy)
    return x0, y0, x1 - x0, y1 - y0


def face_features(gray, box, config, clahe):
    """HOG features of one face, computed exactly like in the notebook."""
    x, y, w, h = expand_box(*box, gray.shape)
    face = cv2.resize(gray[y:y + h, x:x + w], (100, 100))
    if config["use_clahe"]:
        face = clahe.apply(face)
    return HOG.compute(face).flatten().reshape(1, -1)


# ==========================================
# 2b. PREDICTORS (scikit-learn on HOG, or a PyTorch network on RGB crops)
# ==========================================

class SklearnPredictor:
    def __init__(self, config, models_dir=MODELS_DIR):
        self.model = joblib.load(models_dir / config["weights_file"])
        self.config = config
        self.name = config.get("model_name", "SVM")
        self.clahe = cv2.createCLAHE(clipLimit=config["clahe_clip"], tileGridSize=tuple(config["clahe_tile"]))

    def predict(self, frame, gray, box):
        features = face_features(gray, box, self.config, self.clahe)
        return int(self.model.predict(features)[0])


class TorchPredictor:
    def __init__(self, config, models_dir=MODELS_DIR):
        import torch
        import torch.nn as nn
        from PIL import Image
        from torchvision import models, transforms

        self.torch, self.Image = torch, Image
        self.name = config.get("model_name", config["model_type"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        num_classes = len(config["class_names"])

        if config["model_type"] == "resnet18":
            network = models.resnet18(weights=None)
            network.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(network.fc.in_features, num_classes))
            size, mean, std = 128, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        else:  # "cnn": same architecture as in the notebook
            def block(cin, cout, pool=True):
                layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU()]
                return layers + [nn.MaxPool2d(2)] if pool else layers

            network = nn.Sequential(
                nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128),
                              *block(128, 256, pool=False), nn.AdaptiveAvgPool2d((1, 1))),
                nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(256, num_classes)),
            )
            # the notebook's class stores these two parts as .features and .classifier
            state = torch.load(models_dir / config["weights_file"], map_location=self.device, weights_only=True)
            state = {k.replace("features.", "0.", 1).replace("classifier.", "1.", 1): v for k, v in state.items()}
            network.load_state_dict(state)
            size, mean, std = 100, [0.5] * 3, [0.5] * 3

        if config["model_type"] == "resnet18":
            network.load_state_dict(torch.load(models_dir / config["weights_file"],
                                               map_location=self.device, weights_only=True))

        self.network = network.to(self.device).eval()
        self.transform = transforms.Compose([
            transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(mean, std)])

    def predict(self, frame, gray, box):
        x, y, w, h = expand_box(*box, frame.shape)
        rgb = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
        tensor = self.transform(self.Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            return int(self.network(tensor).argmax(dim=1).item())


def create_predictor(config):
    if config["model_type"] == "sklearn":
        return SklearnPredictor(config)
    return TorchPredictor(config)


# ==========================================
# 3. FACE DETECTORS
# ==========================================

class HaarDetector:
    name = "HAAR"

    def __init__(self):
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.cascade.empty():
            raise RuntimeError("Haar cascade file not found in your OpenCV installation.")

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE))
        return [tuple(int(v) for v in face) for face in faces]


class YuNetDetector:
    name = "YUNET"

    def __init__(self, model_path):
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold=0.7, nms_threshold=0.3, top_k=50)

    def detect(self, frame):
        height, width = frame.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)
        boxes = []
        if faces is None:
            return boxes
        for face in faces:
            x, y, w, h = (int(v) for v in face[:4])
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(width, x + w), min(height, y + h)
            if x1 - x0 >= MIN_FACE_SIZE and y1 - y0 >= MIN_FACE_SIZE:
                boxes.append((x0, y0, x1 - x0, y1 - y0))
        return boxes


def ensure_yunet_model(path=YUNET_FILE):
    """Download the YuNet model once (about 230 KB). Returns True if the file is usable."""
    if path.exists() and path.stat().st_size > 100_000:
        return True
    try:
        print("Downloading the YuNet face detector (one time only)...")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(YUNET_URL, timeout=20) as response:
            data = response.read()
        if len(data) < 100_000:
            raise ValueError("unexpected file size")
        path.write_bytes(data)
        return True
    except Exception as error:
        print(f"YuNet download failed ({error}).")
        return False


def create_detector(kind="auto"):
    if kind in ("auto", "yunet") and hasattr(cv2, "FaceDetectorYN") and ensure_yunet_model():
        try:
            return YuNetDetector(YUNET_FILE)
        except Exception as error:
            print(f"Could not start YuNet ({error}).")
    if kind == "yunet":
        print("Falling back to the Haar cascade.")
    return HaarDetector()


# ==========================================
# 4. TEMPORAL SMOOTHING (one track per face)
# ==========================================

class FaceTracker:
    """Keeps the last predictions of each face and returns their majority vote."""

    def __init__(self, window=SMOOTHING_WINDOW, max_missed=MAX_MISSED):
        self.window = window
        self.max_missed = max_missed
        self.tracks = []

    def update(self, boxes, raw_labels):
        smoothed = []
        used = set()
        for (x, y, w, h), label in zip(boxes, raw_labels):
            center = np.array([x + w / 2, y + h / 2])
            best, best_distance = None, 0.75 * max(w, h)
            for index, track in enumerate(self.tracks):
                if index in used:
                    continue
                distance = np.linalg.norm(track["center"] - center)
                if distance < best_distance:
                    best, best_distance = index, distance
            if best is None:
                self.tracks.append({"center": center, "history": deque(maxlen=self.window), "missed": 0})
                best = len(self.tracks) - 1
            track = self.tracks[best]
            used.add(best)
            track["center"] = center
            track["missed"] = 0
            track["history"].append(label)
            smoothed.append(Counter(track["history"]).most_common(1)[0][0])

        for index, track in enumerate(self.tracks):
            if index not in used:
                track["missed"] += 1
        self.tracks = [t for t in self.tracks if t["missed"] <= self.max_missed]
        return smoothed


# ==========================================
# 5. DRAWING
# ==========================================

def draw_face_frame(frame, x, y, w, h, expression):
    length, thickness = 28, 3

    for (px, py, sx, sy) in [(x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)]:
        cv2.line(frame, (px, py), (px + sx * length, py), BLUE, thickness)
        cv2.line(frame, (px, py), (px, py + sy * length), BLUE, thickness)

    label_y = max(0, y - 38)
    cv2.rectangle(frame, (x, label_y), (x + 165, label_y + 32), NAVY, -1)
    cv2.putText(frame, expression.upper(), (x + 8, label_y + 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, PURPLE, 2)


def draw_panel(current_expression, fps, face_count, model_name, detector_name):
    panel = np.zeros((480, 320, 3), dtype=np.uint8)
    panel[:] = NAVY
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(panel, "FACIAL EXPRESSION", (20, 45), font, 0.65, WHITE, 2)
    cv2.putText(panel, "RECOGNITION SYSTEM", (20, 75), font, 0.55, BLUE, 1)
    cv2.line(panel, (20, 100), (300, 100), GRAY, 1)

    cv2.putText(panel, "PREDICTED EXPRESSION", (20, 145), font, 0.5, GRAY, 1)
    cv2.putText(panel, current_expression, (20, 190), font, 0.65, PURPLE, 2)
    cv2.line(panel, (20, 220), (300, 220), GRAY, 1)

    cv2.putText(panel, "PERFORMANCE", (20, 265), font, 0.6, WHITE, 1)
    cv2.putText(panel, f"FPS: {fps:.1f}", (20, 310), font, 0.8, CYAN, 2)
    cv2.putText(panel, f"Faces detected: {face_count}", (20, 355), font, 0.55, WHITE, 1)
    cv2.line(panel, (20, 390), (300, 390), GRAY, 1)

    cv2.putText(panel, f"MODEL: {model_name.upper()}", (20, 415), font, 0.45, BLUE, 1)
    cv2.putText(panel, f"DETECTOR: {detector_name}", (20, 437), font, 0.45, BLUE, 1)
    cv2.putText(panel, "PRESS Q TO EXIT", (20, 465), font, 0.5, GRAY, 1)
    return panel


# ==========================================
# 6. APPLICATION
# ==========================================

class ExpressionApp:
    def __init__(self, predictor, config, detector):
        self.predictor = predictor
        self.config = config
        self.detector = detector
        self.class_names = config["class_names"]
        self.tracker = FaceTracker()
        self.faces = []
        self.labels = []
        self.frame_count = 0
        self.fps = 0.0
        self.previous_time = time.perf_counter()

    def analyse(self, frame):
        """Detect faces, predict their expression and smooth the labels."""
        boxes = self.detector.detect(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        raw_labels = []
        for box in boxes:
            raw_labels.append(self.class_names[self.predictor.predict(frame, gray, box)])

        self.faces = boxes
        self.labels = self.tracker.update(boxes, raw_labels)

    def render(self, frame):
        for (x, y, w, h), label in zip(self.faces, self.labels):
            draw_face_frame(frame, x, y, w, h, label)

        now = time.perf_counter()
        instant_fps = 1 / max(now - self.previous_time, 1e-6)
        self.fps = 0.9 * self.fps + 0.1 * instant_fps if self.fps else instant_fps
        self.previous_time = now

        camera = cv2.resize(frame, (640, 480))
        expression = self.labels[0] if self.labels else "No face detected"
        panel = draw_panel(expression, self.fps, len(self.faces), self.predictor.name, self.detector.name)

        dashboard = np.hstack((camera, panel))
        cv2.rectangle(dashboard, (2, 2), (dashboard.shape[1] - 3, dashboard.shape[0] - 3), BLUE, 2)
        return dashboard

    def step(self, frame):
        self.frame_count += 1
        if self.frame_count % DETECT_EVERY == 0:
            self.analyse(frame)
        return self.render(frame)


def main():
    parser = argparse.ArgumentParser(description="Real-time facial expression recognition")
    parser.add_argument("--detector", choices=["auto", "haar", "yunet"], default="auto")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    config = load_config()
    predictor = create_predictor(config)
    detector = create_detector(args.detector)
    app = ExpressionApp(predictor, config, detector)

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError("Cannot access webcam.")

    window_name = "Facial Expression Recognition"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 540)

    print("Facial Expression Recognition started!")
    print(f"Model: {predictor.name} | Detector: {detector.name}")
    print("Press Q to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # frame = cv2.flip(frame, 1)   # uncomment for a mirror view
            cv2.imshow(window_name, app.step(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Application closed successfully.")


if __name__ == "__main__":
    main()
