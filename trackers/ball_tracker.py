import pickle
import pandas as pd
import numpy as np
from ultralytics import YOLO
import sys
import cv2
import os

sys.path.append('../')
from utils import (measure_distance, get_center_of_bbox)

class BallTracker:
    def __init__(self, model):
        self.model = YOLO(model)
        
    def detect_frames(self, frames, read_reuseable=False, reuse_path=None):
        """
        Runs YOLO on a list of frames and returns raw detections.
        Returns: List of [x, y, x, y...] bounding boxes.
        """
        ball_detections = []

        if read_reuseable and reuse_path is not None and os.path.exists(reuse_path):
            # Load precomputed detections from reuse_path
            with open(reuse_path, 'rb') as f:
                ball_detections = pickle.load(f)
            return ball_detections
        
        for frame in frames:
            # Run inference
            results = self.detect_frame(frame, conf=0.15) # Low conf is okay for small objects
            ball_detections.append(results)
            
            """   # Extract the 'ball' class (assuming class_id=0 for your custom model)
            result = results[0]
            boxes = result.boxes.xyxy.cpu().numpy() # x1, y1, x2, y2
            
            if len(boxes) > 0:
                # Pick the detection with highest confidence
                box = boxes[0] 
                ball_detections.append(box)
            else:
                ball_detections.append(None) # Missed the ball"""
            
        if reuse_path is not None:
            # Save detections for future reuse
            with open(reuse_path, 'wb') as f:
                pickle.dump(ball_detections, f)
                
        return ball_detections

    def interpolate_ball_positions(self, ball_detections):
        """
        Fills in the 'None' gaps using linear interpolation.
        """
        # Convert to pandas for easy interpolation
        data = []
        for box in ball_detections:
            if box is not None:
                # Calculate center point
                x1, y1, x2, y2 = box
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2
                data.append({'x': center_x, 'y': center_y})
            else:
                data.append({'x': np.nan, 'y': np.nan})
        
        df = pd.DataFrame(data)
        
        # Interpolate missing values
        # 'linear' draws a straight line between known points
        df = df.interpolate(method='linear', limit_direction='both')
        
        # Fill remaining NaNs (e.g., if start or end is missing) with nearest valid value
        df = df.bfill().ffill()
        
        return df.to_dict('records')
    
    def detect_frame(self,frame, conf=0.15):
        results = self.model.predict(frame,conf=conf)[0]

        ball_dict = {}
        for box in results.boxes:
            result = box.xyxy.tolist()[0]
            ball_dict[1] = result
        
        return ball_dict
    # the problem is here with ball positions i have to fix it sayisal
    def ball_hit_frames(self,ball_positions):
        ball_positions = [x.get(1,[]) for x in ball_positions if isinstance(x, dict) and x.get(1,[]) != []]
        
        if not ball_positions:
            print("No ball positions found.")
            # Return empty dataframe if no ball detections found
            return pd.DataFrame(columns=['x1','y1','x2','y2','ball_hit'])
        
        # convert the list into pandas dataframe
        df_ball_positions = pd.DataFrame(ball_positions,columns=['x1','y1','x2','y2'])

        df_ball_positions['ball_hit'] = 0

        df_ball_positions['mid_y'] = (df_ball_positions['y1'] + df_ball_positions['y2'])/2
        df_ball_positions['mid_y_rolling_mean'] = df_ball_positions['mid_y'].rolling(window=5, min_periods=1, center=False).mean()
        df_ball_positions['delta_y'] = df_ball_positions['mid_y_rolling_mean'].diff()
        minimum_change_frames_for_hit = 25
        for i in range(1,len(df_ball_positions)- int(minimum_change_frames_for_hit*1.2) ):
            negative_position_change = df_ball_positions['delta_y'].iloc[i] >0 and df_ball_positions['delta_y'].iloc[i+1] <0
            positive_position_change = df_ball_positions['delta_y'].iloc[i] <0 and df_ball_positions['delta_y'].iloc[i+1] >0

            if negative_position_change or positive_position_change:
                change_count = 0 
                for change_frame in range(i+1, i+int(minimum_change_frames_for_hit*1.2)+1):
                    negative_position_change_following_frame = df_ball_positions['delta_y'].iloc[i] >0 and df_ball_positions['delta_y'].iloc[change_frame] <0
                    positive_position_change_following_frame = df_ball_positions['delta_y'].iloc[i] <0 and df_ball_positions['delta_y'].iloc[change_frame] >0

                    if negative_position_change and negative_position_change_following_frame:
                        change_count+=1
                    elif positive_position_change and positive_position_change_following_frame:
                        change_count+=1
            
                if change_count>minimum_change_frames_for_hit-1:
                    df_ball_positions['ball_hit'].iloc[i] = 1

        frame_nums_with_ball_hits = df_ball_positions[df_ball_positions['ball_hit']==1].index.tolist()

        return frame_nums_with_ball_hits

# --- Constants ---
REAL_COURT_WIDTH_METERS = 10.97
MAX_METERS_PER_FRAME = 5.0  # Threshold to ignore teleportation/noise errors

    
""" def get_ball_center(ball_data):
       
            Helper: Extracts the (x, y) center from various ball data formats.
            Returns a numpy array [x, y] or None.
            
            if ball_data is None or len(ball_data) == 0:
                return None

            # Handle Bounding Box [x1, y1, x2, y2]
            if len(ball_data) == 4:
                center_x = (ball_data[0] + ball_data[2]) / 2
                center_y = (ball_data[1] + ball_data[3]) / 2
                return np.array([center_x, center_y])
            
            # Handle Point [x, y]
            elif len(ball_data) == 2:
                return np.array([ball_data[0], ball_data[1]])"
        
        return None 
        """

def calculate_pixels_per_meter(keypoints, real_width=REAL_COURT_WIDTH_METERS):
    """
    Helper: Calculates the scale (pixels per meter) based on court keypoints.
    """
    if keypoints is None or len(keypoints) < 2:
        return None
        
    # Assumption: Index 0 is Top-Left, Index 1 is Top-Right
    p1 = np.array(keypoints[0])
    p2 = np.array(keypoints[1])
    
    width_in_pixels = np.linalg.norm(p1 - p2)
    
    if width_in_pixels == 0:
        return None
        
    return width_in_pixels / real_width

def get_ball_distance_with_keypoints(ball_detections, court_keypoints_per_frame):
    """
    Main Function: Calculates total distance covered by the ball in meters.
    """
    total_distance_meters = 0.0
    
    # 1. Pre-process: Clean the ball data into a valid list of (frame_index, position)
    valid_ball_history = []
    for frame_idx, ball_data in enumerate(ball_detections):
        center = get_center_of_bbox(ball_data)
        if center is not None:
            valid_ball_history.append({"frame_idx": frame_idx, "pos": center})

    # 2. Iterate: Calculate distance between consecutive valid frames
    for i in range(1, len(valid_ball_history)):
        curr_ball = valid_ball_history[i]
        prev_ball = valid_ball_history[i-1]
        
        # Calculate raw movement in pixels
        pixel_distance = np.linalg.norm(curr_ball['pos'] - prev_ball['pos'])
        
        # Get scale for the current frame
        frame_idx = curr_ball['frame_idx']
        current_keypoints = court_keypoints_per_frame[frame_idx]
        pixels_per_meter = calculate_pixels_per_meter(current_keypoints)
        
        if pixels_per_meter:
            distance_meters = pixel_distance / pixels_per_meter
            
            # 3. Filter: Ignore noise (impossible speeds)
            if distance_meters < MAX_METERS_PER_FRAME:
                total_distance_meters += distance_meters

    return round(total_distance_meters, 2)

def draw_bboxes(self,video_frames, player_detections):
    output_video_frames = []
    for frame, ball_dict in zip(video_frames, player_detections):
        # Draw Bounding Boxes
        for track_id, bbox in ball_dict.items():
            x1, y1, x2, y2 = bbox
            cv2.putText(frame, f"Ball ID: {track_id}",(int(bbox[0]),int(bbox[1] -10 )),cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
        output_video_frames.append(frame)
    
    return output_video_frames

# --- Usage Example ---
# 1. Load your CUSTOM trained ball model
# model = YOLO('path/to/best_ball_model.pt')
# tracker = BallTracker(model)

# 2. Get detections
# raw_detections = tracker.detect_frames(video_frames_list)

# 3. Fix the gaps
# smooth_positions = tracker.interpolate_ball_positions(raw_detections)

# smooth_positions is now a continuous list of {'x': 100, 'y': 200}