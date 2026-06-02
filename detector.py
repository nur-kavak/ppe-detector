import cv2
import torch
from ultralytics import YOLO

class PPEDetector:
    def __init__(self, model_path='models/vyra_ppe.pt'):
        """
        Initializes the YOLOv8 model and automatically selects the best hardware backend.
        On an M4 Mac, this will automatically use the 'mps' (Metal Performance Shaders) backend.
        """
        # Fix PyTorch 2.6+ unpickling issues for HuggingFace models
        try:
            import ultralytics.nn.tasks
            torch.serialization.add_safe_globals([ultralytics.nn.tasks.DetectionModel])
        except Exception:
            pass

        # Determine the best device
        if torch.backends.mps.is_available():
            self.device = 'mps'
        elif torch.cuda.is_available():
            self.device = 'cuda'
        else:
            self.device = 'cpu'
            
        print(f"Loading model {model_path} on device: {self.device}")
        
        # Load the model
        self.model = YOLO(model_path)
        
        # Move the model to the appropriate device
        self.model.to(self.device)
        
        # BGR Colors for different PPE items
        self.COLORS = {
            'Hardhat': (0, 255, 0),       # Green
            'Safety Vest': (0, 255, 0),   # Green
            'Goggles': (0, 255, 0),       # Green
            'Gloves': (0, 255, 0),        # Green
            'Mask': (0, 255, 0),          # Green
            'NO-Hardhat': (0, 0, 255),    # Red
            'NO-Safety Vest': (0, 0, 255),# Red
            'NO-Goggles': (0, 0, 255),    # Red
            'NO-Gloves': (0, 0, 255),     # Red
            'NO-Mask': (0, 0, 255),       # Red
            'Fall-Detected': (0, 0, 255), # Red
            'Person': (255, 0, 0),        # Blue
            'Safety Cone': (0, 255, 255), # Yellow
            'Ladder': (0, 255, 255)       # Yellow
        }

    def process_frame(self, frame, conf_threshold=0.25):
        """
        Runs YOLOv8 inference on a single BGR frame.
        Draws custom bounding boxes: Colors assigned per PPE class.
        """
        # Run YOLO inference
        results = self.model(frame, verbose=False, conf=conf_threshold)[0]
        
        annotated_frame = frame.copy()
        
        if results.boxes is not None:
            for box in results.boxes:
                # Extract coordinates
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Extract class and confidence
                class_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = self.model.names[class_id]
                
                # Determine box color
                color = self.COLORS.get(class_name, (0, 255, 0))
                    
                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 3)
                
                # Draw label background
                label = f"{class_name.upper()} {conf:.2f}"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated_frame, (x1, y1 - h - 10), (x1 + w, y1), color, -1)
                
                # Draw label text
                cv2.putText(annotated_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
        return annotated_frame
