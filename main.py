from utils import (read_video, draw_player_stats, save_video)
from trackers import BallTracker, PlayerTracker
from court_line_detector import TennisCourtDetector
from stats import PlayerStatsCalculator


import cv2

def main():
    input_video_path = "input_videos/input_video.mp4"

    video_frames = read_video(input_video_path)

    #detect player 

    player_tracker = PlayerTracker(model_path="yolo11s.pt")

    ball_tracker = BallTracker(model="models/yolo8m_ball_best.pt")

    player_detections = player_tracker.detect_frames(video_frames,read_reusable=True, reuse_path="reusable/player_detections.pkl")

    ball_detections = ball_tracker.detect_frames(video_frames,read_reusable=True, reuse_path="reusable/ball_detections.pkl")
 
    ball_detections = ball_tracker.interpolate_ball_positions(ball_detections)
    print("Ball detections done")


    #trained with yolo8n-pose.pt
    court_model_path = "models/court_best.pt"
    court_line_detector = TennisCourtDetector(model_path=court_model_path)
    #print("twp")
    court_keypoints = court_line_detector.detect(video_frames[0])
    #print("Court keypoints:", court_keypoints)


    player_detections = player_tracker.detect_only_players(court_keypoints, player_detections)
  
    ids = player_tracker.players_id

    ball_hit_frames = ball_tracker.ball_hit_frames(ball_detections)
    

    player_stats_cal = PlayerStatsCalculator(fps=25,player_ids=ids)
    print("hit frames:", ball_hit_frames)
    stats = {
        ids[0]: {"total_shots": 0, "total_speed": 0, "fastest_shot": 0,"shot_speed":0},
        ids[1]: {"total_shots": 0, "total_speed": 0, "fastest_shot": 0,"shot_speed":0}
    }

    for frame_idx in range(len(ball_hit_frames)- 1):
        start_frame = ball_hit_frames[frame_idx]
        end_frame = ball_hit_frames[frame_idx + 1]
        ball_shot_time_seconds = (end_frame - start_frame) / 25.0  # Assuming 25 FPS

        player_id = player_stats_cal.get_hitter_id(frame_idx,ball_detections,player_detections)
       
        shot_speed = player_stats_cal.calculate_shot_speed(ball_detections, court_keypoints, start_frame, end_frame)
        
        stats[player_id]["total_shots"] += 1
        stats[player_id]["total_speed"] += shot_speed

        if shot_speed > stats[player_id]["fastest_shot"]:
            stats[player_id]["fastest_shot"] = shot_speed
        
    print(stats)
        
        
        ## Draw Player Bounding Boxes
        # output_video_frames= player_tracker.draw_bboxes(video_frames, player_detections)
       # output_video_frames= ball_tracker.draw_bboxes(output_video_frames, ball_detections)
            # Draw Player Stats

        
       # output_video_frames = draw_player_stats(output_video_frames,stats_summary)

        #save_video(output_video_frames, "output_videos/output_video.avi")
    
if __name__ == "__main__":
    main()  