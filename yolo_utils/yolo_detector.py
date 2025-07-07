from ultralytics import YOLO

class YOLODetector:
    def __init__(self, model_path="yolov8n.pt", confidence=0.4):
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.person_class_id = 0  # 'person' class in COCO

    def detect_persons(self, frame):
        """
        Runs YOLO on a frame and returns bounding boxes for detected persons.
        Returns a list of (x1, y1, x2, y2) tuples in pixel coordinates.
        """
        results = self.model.predict(frame, classes=[self.person_class_id], conf=self.confidence, verbose=False)
        boxes = []

        for result in results:
            for box in result.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box[:4])
                boxes.append((x1, y1, x2, y2))

        return boxes

    def crop_persons(self, frame):
        """
        Returns list of cropped person images.
        """
        boxes = self.detect_persons(frame)
        crops = []

        height, width = frame.shape[:2]

        for (x1, y1, x2, y2) in boxes:
            # Ensure box is within bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)

            if x2 > x1 and y2 > y1:
                crop = frame[y1:y2, x1:x2]
                crops.append(crop)

        return crops
