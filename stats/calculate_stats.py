import numpy as np

import sys
sys.path.append('../')

from utils import measure_distance, get_center_of_bbox
from constants import REAL_COURT_WIDTH

class PlayerStatsCalculator:
    def  __init__(self, fps=30):
        self.fps = fps
        self.stats = {
            1: {"total_shots": 0, "total_speed": 0, "fastest_shot": 0, "shot_history": []},
            2: {"total_shots": 0, "total_speed": 0, "fastest_shot": 0, "shot_history": []}
        }
    
    def calculate_stats(self, hit_frames, ball_boxes,player_boxes, court_keypoints):
        for frame_idx in hit_frames:
            frame_idx = int(frame_idx)
            player_id = self._get_hitter_id(frame_idx, ball_boxes, player_boxes)
            if player_id is None:
                continue # could not identify hitter

            shot_speed = self._calculate_shot_speed(frame_idx, ball_boxes, court_keypoints)

            self.stats[player_id]["total_shots"] += 1
            self.stats[player_id]["total_speed"] += shot_speed

            if shot_speed > self.stats[player_id]["fastest_shot"]:
                self.stats[player_id]["fastest_shot"] = shot_speed

            #---- optional ----#
            # Save detailed log
            self.stats[player_id]["shot_history"].append({
                "frame": frame_idx,
                "speed_kmh": shot_speed,
                "time": round(frame_idx / self.fps, 2)
            })

            return self.__format__summary()
    
    def _get_hitter_id(self, frame_idx, ball_boxes, player_boxes):

        if frame_idx >= len(ball_boxes) or frame_idx >= len(player_boxes):
            return None
        ball_box = ball_boxes[frame_idx]
        player_in_frame = player_boxes[frame_idx]

        if not ball_box or not player_in_frame:
            return None
        
        ball_center = get_center_of_bbox(ball_box)

        min_distance = float('inf')
        closest_player = None

        #check distance to each player
        for p_id, p_box in player_in_frame.items():
            p_center = get_center_of_bbox(p_box)
            dist = np.linalg.norm(ball_center - p_center)

            if dist < min_distance:
                min_distance = dist
                closest_player = p_id

        return closest_player
    
    def _calculate_shot_speed(self,hit_frame, ball_boxes, court_keypoints):

        start_frame = hit_frame
        end_frame = min(hit_frame +5, len(ball_boxes)-1)

        if end_frame <= start_frame:
            return 0.0
        
        p1 = get_center_of_bbox(ball_boxes[start_frame])
        p2 = get_center_of_bbox(ball_boxes[end_frame])

        if p1 is None or p2 is None:
            return 0.0
        
        pixel_dist = np.linalg.norm(p2 - p1)

        kps = court_keypoints[start_frame]
        if kps is None: return 0.0

        court_width_pixels = np.linalg.norm(np.array(kps[0]) - np.array(kps[1]))
        if court_width_pixels == 0 : return 0.0

        pixel_per_meter = court_width_pixels/REAL_COURT_WIDTH
        dist_meters = pixel_dist / pixel_per_meter

        time_s = (end_frame - start_frame)/self.fps
        speed_kmh = (dist_meters / time_s) * 3.6

        return round(speed_kmh, 1)
    
    def __format__summary(self):

        summary = {}
        for player_id in [1, 2]:
            shots = self.stats[player_id]["total_shots"]
            avg_speed = 0.0
            if shots > 0:
                avg_speed = self.stats[player_id]["total_speed"] / shots
                summary[player_id] = {
                    "shot_count": shots,
                    "total_speed (km/h)": round(self.stats[player_id]["total_speed"], 1),
                    "average_speed (km/h)":round(avg_speed, 1),
                    "fastest_shot (km/h)": round(self.stats[player_id]["fastest_shot"], 1)
                } 
        return summary