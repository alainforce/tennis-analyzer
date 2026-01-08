from ultralytics import YOLO
import cv2
import torch

class TennisCourtDetector:
    def __init__(self, model_path):
        """
        Initializes the YOLO model.
        :param model_path: Path to your trained 'best.pt' file
        """
        self.model = YOLO(model_path)
        # Check if GPU is available (MPS for Mac, CUDA for Nvidia, else CPU)
        self.device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
        print(f"TennisCourtDetector loaded on device: {self.device}")

    def detect(self, frame):
        """
        Runs inference on a single video frame.
        :param frame: The video frame (image)
        :return: keypoints (list of [x, y] coordinates) or None if no court found
        """
        # conf=0.5 ensures we only get high-confidence detections
        results = self.model.predict(frame, conf=0.5, device=self.device, verbose=False)
        
        # Check if any objects were detected
        if not results or len(results[0].boxes) == 0:
            return None

        # Extract keypoints from the first result (assuming 1 court per frame)
        # result.keypoints.xy returns a Tensor of shape (1, N_points, 2)
        keypoints = results[0].keypoints.xy.cpu().numpy()[0]
        
        return keypoints

    def draw_keypoints(self, frame, keypoints):
        """
        Visualizes the detected keypoints on the frame.
        :param frame: The video frame
        :param keypoints: The list of [x, y] coordinates
        :return: The annotated frame
        """
        # Loop through points and draw circles
        # i is the index (0, 1, 2...), point is the [x, y]
        for i, point in enumerate(keypoints):
            x, y = int(point[0]), int(point[1])
            
            # Draw a circle: (image, center, radius, color, thickness)
            cv2.circle(frame, (x, y), 7, (0, 0, 255), -1) # Red dots
            
            # Optional: Write the index number near the dot (helps debug order)
            cv2.putText(frame, str(i), (x - 10, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
        return frame
    
    def draw_keypoints_on_video(self, video_frames, keypoints):
        output_video_frames = []
        for frame in video_frames:
            frame = self.draw_keypoints(frame, keypoints)
            output_video_frames.append(frame)
        return output_video_frames