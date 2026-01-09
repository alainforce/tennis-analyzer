import numpy as np
from constants import REAL_COURT_WIDTH

class PlayerStatsCalculator:
    def __init__(self, fps=30):
        self.fps = fps
        # Dictionnaire pour stocker les stats séparées par ID
        # Format: { player_id: {'shots': 0, 'total_speed': 0, 'max_speed': 0, 'last_speed': 0} }
        self.player_stats = {}
        
    def _get_center(self, bbox):
        """
        Calcule le centre. Fonctionne pour Balle ET Joueur maintenant (format xyxy).
        bbox: [x1, y1, x2, y2]
        """
        x1, y1, x2, y2 = bbox
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        return np.array([center_x, center_y])
    
    def update_shot_stats(self, player_id, speed):
        """ Appelé quand une frappe est détectée """
        if player_id is None:
            return

        # Si le joueur n'existe pas encore, on l'initialise
        if player_id not in self.player_stats:
            self.player_stats[player_id] = {'shots': 0, 'total_speed': 0, 'max_speed': 0, 'last_speed': 0}
        
        stats = self.player_stats[player_id]
        
        # Mise à jour
        stats['shots'] += 1
        stats['total_speed'] += speed
        stats['last_speed'] = speed
        if speed > stats['max_speed']:
            stats['max_speed'] = speed
        return

    def get_stats_display_data(self):
        """ Formate les données pour visualizer.py """
        results = []
        # On trie les IDs pour que l'affichage reste stable (Player 1 toujours à gauche)
        sorted_ids = sorted(self.player_stats.keys())
        
        for pid in sorted_ids:
            stats = self.player_stats[pid]
            # Calcul de la moyenne à la volée
            avg_speed = stats['total_speed'] / stats['shots'] if stats['shots'] > 0 else 0
            
            results.append({
                'id': pid,
                'shots': int(stats['shots']),
                'last_speed': round(stats['last_speed'], 1),
                'max_speed': round(stats['max_speed'], 1),
                'avg_speed': round(avg_speed, 1)
            })
        return results
    
    def get_hitter_id(self, frame_idx, ball_boxes, player_boxes):
        if frame_idx >= len(ball_boxes) or frame_idx >= len(player_boxes):
            return None
            
        ball_dict = ball_boxes[frame_idx]
        player_dict = player_boxes[frame_idx]

        if not ball_dict or 1 not in ball_dict:
            return None
        
        ball_center = self._get_center(ball_dict[1])

        min_dist = float('inf')
        closest_id = None

        for p_id, p_bbox in player_dict.items():
            player_center = self._get_center(p_bbox)
            dist = np.linalg.norm(ball_center - player_center)
            
            # Seuil de distance (en pixels) pour considérer la frappe
            if dist < min_dist and dist < 300: # Tu peux ajuster 100
                min_dist = dist
                closest_id = p_id

        return closest_id
    
    def calculate_shot_speed(self, ball_boxes, court_keypoints, start_frame, end_frame):
        if end_frame <= start_frame:
            return 0.0
        
        if start_frame >= len(ball_boxes) or end_frame >= len(ball_boxes):
            return 0.0

        start_ball = ball_boxes[start_frame]
        end_ball = ball_boxes[end_frame]

        if 1 not in start_ball or 1 not in end_ball:
            return 0.0

        p1 = self._get_center(start_ball[1])
        p2 = self._get_center(end_ball[1])
        pixel_dist = np.linalg.norm(p2 - p1)

        # Gestion Court Keypoints
        if start_frame >= len(court_keypoints):
            return 0.0
        kps = court_keypoints[start_frame]
        
        # On suppose que kps[0] et kps[1] sont la largeur du court
        if kps is None or len(kps) < 2:
            return 0.0
            
        pt_a = np.array(kps[0])
        pt_b = np.array(kps[1])
        court_width_pixels = np.linalg.norm(pt_a - pt_b)

        if court_width_pixels == 0:
            return 0.0

        pixels_per_meter = court_width_pixels / REAL_COURT_WIDTH
        dist_meters = pixel_dist / pixels_per_meter

        time_s = (end_frame - start_frame) / self.fps
        speed_kmh = (dist_meters / time_s) * 3.6

        return round(speed_kmh, 1)