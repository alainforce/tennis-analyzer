import pickle
import pandas as pd
import numpy as np
from ultralytics import YOLO
import sys
import cv2
import os

sys.path.append('../')
from utils import (measure_distance, get_center_of_bbox)
import constants 

class BallTracker:
    def __init__(self, model):
        self.model = YOLO(model)
        
    def detect_frames(self, frames, read_reusable=False, reuse_path=None):
        """
        Runs YOLO on a list of frames and returns raw detections.
        Returns: List of [x, y, x, y...] bounding boxes.
        """
        ball_detections = []

        if read_reusable and reuse_path is not None and os.path.exists(reuse_path):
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
        ball_positions = [x.get(1,[]) for x in ball_detections]
 
        
        df = pd.DataFrame(ball_positions, columns=['x1','y1','x2','y2'])
        
        # Interpolate missing values
        # 'linear' draws a straight line between known points
            # interpolate the missing values
        df = df.interpolate()
    
        
        # Fill remaining NaNs (e.g., if start or end is missing) with nearest valid value
        df = df.bfill().ffill()
        ball_positions = [{1:x} for x in df.to_numpy().tolist()]
        
        return ball_positions
    
    def detect_frame(self,frame, conf=0.15):
        results = self.model.predict(frame,conf=conf)[0]

        ball_dict = {}
        for box in results.boxes:
            result = box.xyxy.tolist()[0]
            ball_dict[1] = result
        
        return ball_dict
    # the problem is here with ball positions i have to fix it sayisal
    def ball_hit_frames(self, ball_detections):
        import pandas as pd

        # 1. ROBUST DATA CREATION
        # Ensure we always have [x1, y1, x2, y2] or [NaN, NaN, NaN, NaN]
        ball_positions = []
        for x in ball_detections:
            if 1 in x:
                ball_positions.append(x[1])
            else:
                ball_positions.append([None, None, None, None]) # Use None so pandas sees it as NaN

        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])
        df_ball_positions['ball_hit'] = 0

        # 2. FILL MISSING DATA (Interpolation)
        # This fixes the "empty array" issue by connecting the dots between detections
        df_ball_positions = df_ball_positions.interpolate()
        
        # Fill any remaining NaNs at the start/end (bfill/ffill) to prevent crashes
        df_ball_positions = df_ball_positions.bfill().ffill()

        # 3. Calculate Smooth Position
        df_ball_positions['center_y'] = (df_ball_positions['y1'] + df_ball_positions['y2']) / 2
        
        # Reduced window size for faster reaction to hits
        df_ball_positions['center_y_rolling_mean'] = df_ball_positions['center_y'].rolling(window=5, min_periods=1, center=False).mean()
        
        # Calculate Delta (Speed/Direction)
        df_ball_positions['delta_y'] = df_ball_positions['center_y_rolling_mean'].diff()

        # --- TUNING: LOWER THIS VALUE ---
        # 25 is too high (0.8 seconds). 10-15 is better for fast shots.
        minimum_change_frames_for_hit = 25

        # 4. Iterate to find hits
        # We stop early to prevent index out of bounds
        for i in range(1, len(df_ball_positions) - int(minimum_change_frames_for_hit * 1.2)):
            
            current_delta = df_ball_positions['delta_y'].iloc[i]
            next_delta = df_ball_positions['delta_y'].iloc[i+1]

            # Logic: 
            # Y increases DOWNWARDS in images.
            # Ball going Down (Delta > 0) -> Hit -> Ball going Up (Delta < 0)
            # This detects Racket Hits and Floor Bounces
            negative_position_change = current_delta > 0 and next_delta < 0
            positive_position_change = current_delta < 0 and next_delta > 0

            if negative_position_change or positive_position_change:
                change_count = 0 
                
                # Check the NEXT few frames to confirm it wasn't just noise
                for change_frame in range(i + 1, i + int(minimum_change_frames_for_hit * 1.2) + 1):
                    
                    future_delta = df_ball_positions['delta_y'].iloc[change_frame]
                    
                    # Logic: We are looking for the NEW trend to continue
                    # If we switched to NEGATIVE (Up), future delta should stay NEGATIVE
                    negative_position_change_following_frame = current_delta > 0 and future_delta < 0
                    
                    # If we switched to POSITIVE (Down), future delta should stay POSITIVE
                    positive_position_change_following_frame = current_delta < 0 and future_delta > 0

                    if negative_position_change and negative_position_change_following_frame:
                        change_count += 1
                    elif positive_position_change and positive_position_change_following_frame:
                        change_count += 1
                
                # Use a slightly relaxed threshold (e.g., 80% of the frames must match)
                # This handles occasional jitter
                if change_count > minimum_change_frames_for_hit * 0.8:
                    df_ball_positions.loc[i, 'ball_hit'] = 1

        frame_nums_with_ball_hits = df_ball_positions[df_ball_positions['ball_hit'] == 1].index.tolist()

        return frame_nums_with_ball_hits


    def calculate_pixels_per_meter(keypoints, real_width=constants.REAL_COURT_WIDTH):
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
