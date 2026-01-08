import numpy as np
import sys
# sys.path.append('../') # Uncomment if needed

from constants import REAL_COURT_WIDTH

class PlayerStatsCalculator:
    def __init__(self, fps=30):
        """
        player_ids: List of the two main player IDs you want to track (e.g. [1, 4])
        """
        self.fps = fps
        
        # Initialize stats for specific players only
        self.stats =  {"total_shots": 0, "total_speed": 0, "fastest_shot": 0}
        
    
    # --- HELPER 1: Handle Ball Format [x1, y1, x2, y2] ---
    def _get_ball_center(self, bbox):
        x1, y1, x2, y2 = bbox
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        return np.array([center_x, center_y])

    # --- HELPER 2: Handle Player Format [x, y, w, h] ---
    def _get_player_center(self, bbox):
        x, y, w, h = bbox
        center_x = int(x + (w / 2))
        center_y = int(y + (h / 2))
        return np.array([center_x, center_y])

    """    def calculate_stats(self, frame_idx, ball_boxes, player_boxes, court_keypoints):
            
            # 1. Identify who hit the ball
            player_id = self.get_hitter_id(frame_idx, ball_boxes, player_boxes)
            
            # If no one is close enough, or it's a player we aren't tracking (like a referee), skip
            if player_id is None or player_id not in self.stats:
                return None

            # 2. Calculate Speed
            shot_speed = self._calculate_shot_speed(frame_idx, ball_boxes, court_keypoints)

            # 3. Update Stats
            self.stats["total_shots"] += 1
            self.stats["total_speed"] += shot_speed

            if shot_speed > self.stats[player_id]["fastest_shot"]:
                self.stats[player_id]["fastest_shot"] = shot_speed

            # 4. Save detailed log
            self.stats[player_id]["shot_history"].append({
                "frame": frame_idx,
                "speed_kmh": shot_speed,
                "time": round(frame_idx / self.fps, 2)
            })

            return self.__format__summary()"""
    
    def get_hitter_id(self, frame_idx, ball_boxes, player_boxes):
        # Bounds Check
        if frame_idx >= len(ball_boxes) or frame_idx >= len(player_boxes):
            return None
            
        ball_dict = ball_boxes[frame_idx]
        player_dict = player_boxes[frame_idx]

        # Check if ball exists
        if not ball_dict or 1 not in ball_dict:
            return None
        
        # EXTRACT BALL BOX (Correctly handling the Dict)
        ball_bbox = ball_dict[1] # [x1, y1, x2, y2]
        ball_center = self._get_ball_center(ball_bbox)

        min_distance = float('inf')
        closest_player = None

        # Check distance to each player
        for p_id, p_box in player_dict.items():
            # EXTRACT PLAYER BOX [x, y, w, h]
            p_center = self._get_player_center(p_box)
            
            dist = np.linalg.norm(ball_center - p_center)

            # Threshold: Player must be within 200 pixels (adjust as needed)
            if dist < min_distance and dist < 200:
                min_distance = dist
                closest_player = p_id

        return closest_player
    
    def calculate_shot_speed(self, ball_boxes, court_keypoints,start_frame,end_frame):
        # Look 5 frames ahead to calculate distance traveled
        """        start_frame = hit_frame
        end_frame = min(hit_frame + 5, len(ball_boxes) - 1)"""

        if end_frame <= start_frame:
            return 0.0
        
        # FIX: Extract the list from the dictionary first!
        start_ball_dict = ball_boxes[start_frame]
        end_ball_dict = ball_boxes[end_frame]

        if 1 not in start_ball_dict or 1 not in end_ball_dict:
            return 0.0

        p1 = self._get_ball_center(start_ball_dict[1])
        p2 = self._get_ball_center(end_ball_dict[1])
        
        pixel_dist = np.linalg.norm(p2 - p1)

        # Handle Keypoints safely
        if start_frame >= len(court_keypoints):
            return 0.0
            
        kps = court_keypoints[start_frame]
        # Check if kps is valid (needs at least 2 points to measure width)
        if kps is None or len(kps) < 2: 
            return 0.0

        # Assuming first 2 keypoints define the court width (e.g. 0 and 1 are top-left and top-right)
        # Adjust indices [0] and [3] or [0] and [1] based on your specific keypoint order
        court_width_pixels = np.linalg.norm(np.array(kps[0]) - np.array(kps[1])) # Modification might be needed here based on your keypoint structure
        
        if court_width_pixels == 0: 
            return 0.0

        pixel_per_meter = court_width_pixels / REAL_COURT_WIDTH
        dist_meters = pixel_dist / pixel_per_meter

        time_s = (end_frame - start_frame) / self.fps
        speed_kmh = (dist_meters / time_s) * 3.6

        return round(speed_kmh, 1)
    
"""    def __format__summary(self):
        summary = {}
        # Iterate over the ACTUAL players we are tracking
        for player_id in self.stats.keys():
            shots = self.stats[player_id]["total_shots"]
            avg_speed = 0.0
            
            if shots > 0:
                avg_speed = self.stats[player_id]["total_speed"] / shots
            
            summary = {
                "shot_count": shots,
                "total_speed_sum": round(self.stats["total_speed"], 1),
                "average_speed_kmh": round(avg_speed, 1),
                "fastest_shot_kmh": round(self.stats["fastest_shot"], 1)
            } 
        
        # print("Player Stats Summary:", summary) # Optional: Un-comment to print every frame
        return summary"""