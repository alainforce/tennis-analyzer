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
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        
    def detect_frames(self, frames, read_reusable=False, reuse_path=None):
        ball_detections = []

        if read_reusable and reuse_path is not None and os.path.exists(reuse_path):
            with open(reuse_path, 'rb') as f:
                ball_detections = pickle.load(f)
            return ball_detections
        
        for frame in frames:
            ball_detections.append(self.detect_frame(frame, conf=0.15))
            
        if reuse_path is not None:
            with open(reuse_path, 'wb') as f:
                pickle.dump(ball_detections, f)
                
        return ball_detections

    def detect_frame(self, frame, conf=0.15):
        results = self.model.predict(frame, conf=conf)[0]
        ball_dict = {}
        
        if len(results.boxes) > 0:
            # result est en format xyxy [x1, y1, x2, y2]
            result = results.boxes.xyxy.tolist()[0]
            ball_dict[1] = result
        
        return ball_dict

    def interpolate_ball_positions(self, ball_detections):
        """
        Remplit les positions manquantes par interpolation linéaire.
        """
        # 1. Convertir la liste de dicts en liste de listes (avec NaN si vide)
        ball_positions_list = []
        for d in ball_detections:
            if 1 in d:
                ball_positions_list.append(d[1])
            else:
                # IMPORTANT : Mettre des NaN pour que pandas puisse interpoler
                ball_positions_list.append([np.nan, np.nan, np.nan, np.nan]) 
        
        # 2. Créer DataFrame et interpoler
        df = pd.DataFrame(ball_positions_list, columns=['x1', 'y1', 'x2', 'y2'])
        df = df.interpolate()
        
        # Remplir les bords (début/fin) avec la valeur la plus proche
        df = df.bfill().ffill()
        
        # 3. Reconstruire la liste de dictionnaires
        ball_detections_interpolated = []
        for row in df.to_numpy().tolist():
            ball_detections_interpolated.append({1: row})
        
        return ball_detections_interpolated

    def ball_hit_frames(self, ball_detections):
        """
        Détecte les moments où la balle est frappée (changement brusque de direction Y).
        Supposons que ball_detections est déjà interpolé.
        """
        # Extraction propre
        ball_positions = []
        for x in ball_detections:
            if 1 in x:
                ball_positions.append(x[1])
            else:
                ball_positions.append([np.nan]*4)

        df = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])
        df['ball_hit'] = 0

        # Sécurité si l'interpolation n'était pas faite avant (bfill/ffill)
        df = df.bfill().ffill()

        df['center_y'] = (df['y1'] + df['y2']) / 2
        df['center_y_rolling'] = df['center_y'].rolling(window=5, min_periods=1, center=False).mean()
        df['delta_y'] = df['center_y_rolling'].diff()

        minimum_change_frames = 25

        for i in range(1, len(df) - int(minimum_change_frames * 1.2)):
            curr_delta = df['delta_y'].iloc[i]
            next_delta = df['delta_y'].iloc[i+1]

            if pd.isna(curr_delta) or pd.isna(next_delta):
                continue

            # Détection inversion (Haut->Bas ou Bas->Haut)
            inv_neg = curr_delta > 0 and next_delta < 0
            inv_pos = curr_delta < 0 and next_delta > 0

            if inv_neg or inv_pos:
                count = 0
                for j in range(i + 1, i + int(minimum_change_frames * 1.2) + 1):
                    if j >= len(df): break
                    future_delta = df['delta_y'].iloc[j]
                    
                    if inv_neg and (curr_delta > 0 and future_delta < 0):
                        count += 1
                    elif inv_pos and (curr_delta < 0 and future_delta > 0):
                        count += 1
                
                if count > minimum_change_frames * 0.8:
                    df.loc[i, 'ball_hit'] = 1

        return df[df['ball_hit'] == 1].index.tolist()

    def draw_bboxes(self, video_frames, ball_detections):
        output_video_frames = []
        for frame, ball_dict in zip(video_frames, ball_detections):
            for track_id, bbox in ball_dict.items():
                x1, y1, x2, y2 = bbox
                cv2.putText(frame, "Ball", (int(x1), int(y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
            output_video_frames.append(frame)
        return output_video_frames