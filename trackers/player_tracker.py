import pickle
from ultralytics import YOLO
import cv2

import numpy as np

class PlayerTracker:
    def __init__(self, model_path):

        self.player_model = YOLO(model_path)
        self.players_id = []
        # Initialize other necessary attributes for player tracking


    # 1. Load the standard model for human detection
    # 'yolov8m.pt' is a good balance of speed and accuracy for players
   
    def detect_frame(self, frame):
        results = self.player_model.track(frame, persist=True, classes=0)  # classes=0 for 'person'
        #player dictionnary to hold player info
        player_dict = {}
        boxes = results[0].boxes.xywh.cpu().tolist()
        track_ids = results[0].boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, track_ids):  
            # Store bounding box with track ID as key
            player_dict[track_id] = box  

        return player_dict
    def detect_frames(self, frames, read_reusable=False, reuse_path=None):

        if read_reusable and reuse_path is not None:
            # Load precomputed detections from reuse_path
            # Implement loading logic here
            with open(reuse_path, 'rb') as f:
                player_detections = pickle.load(f)
            print(("Loaded player detections from", reuse_path))
            return player_detections
            
        players_detected = []
        for frame in frames:
            players = self.detect_frame(frame)
            print("Detected players:", players)
            players_detected.append(players)

        if reuse_path is not None:
            # Save detections for future reuse
            with open(reuse_path, 'wb') as f:
                pickle.dump(players_detected, f)
        print("ahhhh")
        return players_detected
    
    def detect_only_players(self, court_keypoints, player_detections):
        player_detections_first_frame = player_detections[0]
        self.players_id = self.choose_players(court_keypoints, player_detections_first_frame)
        players = []
        for dict in player_detections:
            player_dict = {track_id: bbox for track_id, bbox in dict.items() if track_id in self.players_id}
            players.append(player_dict)
        return players
    
    def choose_players(self, court_keypoints, player_detections):
        import numpy as np

        # 1. Standardize Keypoints
        if isinstance(court_keypoints, list):
            if len(court_keypoints) > 0 and isinstance(court_keypoints[0], list):
                 court_keypoints = np.array(court_keypoints[0])
            else:
                 court_keypoints = np.array(court_keypoints)
        
        # 2. Calculate Boundaries
        net_y = np.mean(court_keypoints[:, 1])
        min_court_x = np.min(court_keypoints[:, 0])
        max_court_x = np.max(court_keypoints[:, 0])
        court_width = max_court_x - min_court_x
        
        # Margin for horizontal filter
        margin = court_width * 0.5
        valid_min_x = min_court_x - margin
        valid_max_x = max_court_x + margin

        player_top = None
        player_bottom = None
        max_area_top = 0
        max_area_bottom = 0

        # 3. Analyze each person
        for track_id, box in player_detections.items():
            # --- FIX IS HERE: UNPACK AS XYWH ---
            x, y, w, h = box 
            
            # Calculate Centers correctly
            person_center_x = x + (w / 2)
            person_center_y = y + (h / 2)
            area = w * h

            # Horizontal Filter
            if person_center_x < valid_min_x or person_center_x > valid_max_x:
                continue

            # Top vs Bottom Logic
            if person_center_y < net_y:
                # Top Court
                if area > max_area_top:
                    max_area_top = area
                    player_top = track_id
            else:
                # Bottom Court
                if area > max_area_bottom:
                    max_area_bottom = area
                    player_bottom = track_id

        chosen_players = [] 
        if player_top is not None:
            chosen_players.append(player_top)
        if player_bottom is not None:
            chosen_players.append(player_bottom)

        print("Chosen players:", chosen_players)

        return chosen_players

    def draw_bboxes(self,video_frames, player_detections):
        output_video_frames = []
        for frame, player_dict in zip(video_frames, player_detections):
            # Draw Bounding Boxes
            for track_id, bbox in player_dict.items():
                x1, y1, x2, y2 = bbox
                cv2.putText(frame, f"Player ID: {track_id}",(int(bbox[0]),int(bbox[1] -10 )),cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            output_video_frames.append(frame)
        
        return output_video_frames


            