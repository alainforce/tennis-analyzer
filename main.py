from utils import (read_video, draw_player_stats, save_video)
from trackers.ball_tracker import BallTracker
from trackers.player_tracker import PlayerTracker
from court_line_detector import TennisCourtDetector
from stats.calculate_stats import PlayerStatsCalculator


import cv2

def main():
    input_video_path = "input_videos/input_video.mp4"

    video_frames = read_video(input_video_path)

    #detect player 

    player_tracker = PlayerTracker(model_path="yolo11s.pt")

    ball_tracker = BallTracker(model="models/yolo8m_ball_best.pt")

    player_detections = player_tracker.detect_frames(video_frames, reuse_path="reuseable/player_detections.pkl")

    ball_detections = ball_tracker.detect_frames(video_frames, reuse_path="reuseable/ball_detections.pkl")
    ball_detections = ball_tracker.interpolate_ball_positions(ball_detections)
    print("Ball detections done")

    #trained with yolo8n-pose.pt
    court_model_path = "models/court_best.pt"
    court_line_detector = TennisCourtDetector(model_path=court_model_path)
    print("twp")
    court_keypoints = court_line_detector.detect(video_frames[0])
    print("Court keypoints:", court_keypoints)

    player_detections = player_tracker.detect_only_players(court_keypoints, player_detections)

    ball_hit_frames = ball_tracker.ball_hit_frames(ball_detections)

    player_stats_cal = PlayerStatsCalculator()
    stats_summary = player_stats_cal.calculate_stats(ball_hit_frames, ball_detections, player_detections, court_keypoints)

    ## Draw Player Bounding Boxes
    output_video_frames= player_tracker.draw_bboxes(video_frames, player_detections)
    output_video_frames= ball_tracker.draw_bboxes(output_video_frames, ball_detections)
        # Draw Player Stats
    output_video_frames = draw_player_stats(output_video_frames,stats_summary)

    save_video(output_video_frames, "output_videos/output_video.avi")

if __name__ == "__main__":
    main()  