from utils import (read_video, save_video,Visualizer)
from constants import REAL_COURT_WIDTH
from trackers import PlayerTracker, BallTracker
from court_line_detector import TennisCourtDetector
from stats import PlayerStatsCalculator
import cv2
import pandas as pd

def main():
    # 1. Configuration des chemins
    input_video_path = "input_videos/ttoutput.mp4"
    output_video_path = "ouput_videos/new_v1_video.avi"
    
    # Modèles (Assure-toi que les fichiers .pt sont bien dans ces dossiers)
    player_model_path = "yolov8m.pt"
    ball_model_path = "models/yolo8m_ball_best.pt"
    court_model_path = "models/court_best.pt" # Ton modèle de détection de court

    # 2. Lecture de la vidéo
    print("Lecture de la vidéo...")
    video_frames = read_video(input_video_path)
    
    # 3. Initialisation des Trackers
    player_tracker = PlayerTracker(model_path=player_model_path)
    ball_tracker = BallTracker(model_path=ball_model_path)
    court_line_detector = TennisCourtDetector(model_path=court_model_path)
    stats_calculator = PlayerStatsCalculator(fps=30) # Ajuste les FPS selon ta vidéo (24, 30, 60...)
    vizu = Visualizer()

    # 4. Détections
    print("Détection de la balle...")
    # we use pickle only in dev mod 
    ball_detections = ball_tracker.detect_frames(video_frames, read_reusable=False,reuse_path="reusable/ball_detection.pkl")
    
    print("Détection des joueurs...")
    player_detections = player_tracker.detect_frames(video_frames, read_reusable=False, reuse_path="reusable/player_detection.pkl")
    
    print("Détection des lignes du court...")
    court_keypoints = []
    for frame in video_frames:
        # On détecte les lignes frame par frame
        kps = court_line_detector.detect(frame)
        court_keypoints.append(kps)

    # 5. Post-Processing (Nettoyage)
    print("Filtrage des joueurs et interpolation...")
    
    # A. Filtrer les joueurs : On garde ceux qui sont proches du court (basé sur la frame 0)
    # Si court_keypoints[0] est None, on prend le premier valide trouvé
    valid_court_kps = next((kps for kps in court_keypoints if kps is not None), None)
    
    if valid_court_kps is not None:
        player_detections = player_tracker.detect_only_players(valid_court_kps, player_detections)
    else:
        print("ATTENTION: Aucun court détecté. Le filtrage des joueurs peut échouer.")
    
    # B. Interpoler la balle (boucher les trous)
    ball_detections = ball_tracker.interpolate_ball_positions(ball_detections)
    
    # 6. Détection des frappes (Hits)
    print("Analyse des frappes...")
    ball_hit_frames = ball_tracker.ball_hit_frames(ball_detections)
    print(f"Frappes détectées aux frames : {ball_hit_frames}")

    # 7. Dessin et Stats
    print("Génération de la vidéo finale...")
    output_video_frames = []
    
    for i, frame in enumerate(video_frames):
        # On travaille sur une copie pour ne pas modifier l'original
        frame_to_draw = frame.copy()
        
        # A. Dessiner le Court
        if court_keypoints[i] is not None:
            frame_to_draw = court_line_detector.draw_keypoints(frame_to_draw, court_keypoints[i])
        
        # B. Dessiner la Balle
        frame_to_draw = ball_tracker.draw_bboxes([frame_to_draw], [ball_detections[i]])[0]
        
        # C. Dessiner les Joueurs
        frame_to_draw = player_tracker.draw_bboxes([frame_to_draw], [player_detections[i]])[0]
        
        # D. Afficher les Stats si une frappe vient d'avoir lieu
        if i in ball_hit_frames:
            # 1. Identifier le tireur
            player_id = stats_calculator.get_hitter_id(i, ball_detections, player_detections)
            
            # 2. Calculer la vitesse (entre frame i et i+5)
            # On passe toute la liste court_keypoints pour avoir l'échelle correcte à ce moment
            speed = stats_calculator.calculate_shot_speed(ball_detections, court_keypoints, i, i+5)
            
            print(f"Frame {i}: Joueur {player_id} a frappé à {speed} km/h")

            if player_id is not None:
                stats_calculator.update_shot_stats(player_id, speed)
                print(f"Frame {i}: Hit Player {player_id} ({speed} km/h)")
            
            if court_keypoints[i] is not None:
                frame_to_draw = court_line_detector.draw_keypoints(frame_to_draw, court_keypoints[i])
        
            frame_to_draw = ball_tracker.draw_bboxes([frame_to_draw], [ball_detections[i]])[0]
            frame_to_draw = player_tracker.draw_bboxes([frame_to_draw], [player_detections[i]])[0]
            
            
            # Affichage sur la vidéo (simple)
            cv2.putText(frame_to_draw, f"HIT! Speed: {speed} km/h", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                # C. DESSINER LE TABLEAU DE BORD (DASHBOARD)
                # On récupère les données formatées
        stats_display_data = stats_calculator.get_stats_display_data()
        frame_to_draw = vizu.draw_stats_dashboard(frame_to_draw, stats_display_data)

        output_video_frames.append(frame_to_draw)


    # 8. Sauvegarde
    print(f"Sauvegarde dans {output_video_path}...")
    save_video(output_video_frames, output_video_path)
    print("Terminé !")

if __name__ == "__main__":
    main()