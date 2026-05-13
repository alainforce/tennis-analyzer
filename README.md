# Tennis Analyzer 🎾

Tennis Analyzer is a computer vision-based project designed to analyze tennis matches from video footage. It leverages deep learning (YOLO) to track players and the ball, detects court boundaries, and calculates performance statistics such as shot speed and player distance.

## 🚀 Features

- **Player Tracking:** Real-time tracking of players using YOLOv8.
- **Ball Tracking:** Specialized ball detection and tracking with position interpolation to handle occlusion and high-speed movement.
- **Court Detection:** Automatic detection of tennis court lines and keypoints to provide spatial context.
- **Shot Analysis:** Automatic detection of ball hits and calculation of shot speeds.
- **Statistics Dashboard:** Visual overlay of match statistics, including shot speed and player performance.
- **Video Processing:** Tools for reading, processing, and saving analyzed video files.

## 📂 Project Structure

```text
tennis_analyzer/
├── main.py                     # Entry point of the application
├── trackers/                   # YOLO-based tracking modules for players and balls
│   ├── ball_tracker.py
│   └── player_tracker.py
├── court_line_detector/        # Logic for detecting tennis court boundaries
│   └── court_line.py
├── stats/                      # Statistics calculation and data management
│   └── calculate_stats.py
├── utils/                      # Helper functions for video I/O, drawing, and geometry
│   ├── video_utils.py
│   ├── bbx_utils.py
│   ├── draw_stats.py
│   └── measures.py
├── constants/                  # Project-wide constants (e.g., court dimensions)
├── training/                   # Notebooks and configs for training custom models
├── models/                     # Pre-trained and custom-trained YOLO models
└── input_videos/               # Source videos for analysis
```

## 📂 Datasets

This project utilizes several datasets for training its deep learning models:

- **Ball Detection:** The [Tennis Ball Detection Dataset](https://universe.roboflow.com/viren-dhanwani/tennis-ball-detection) (Version 6) from Roboflow was used to train the specialized ball tracking model.
- **Court Line Detection:** A custom dataset focusing on tennis court keypoints (14 keypoints) was used to train the YOLO-pose model for court boundary detection.

> [!IMPORTANT]
> The training data folders (`training/data/` and `training/yolo_dataset/`) are approximately 7GB each (14GB total). These are used only for training purposes and are excluded from the repository via `.gitignore` to maintain a lightweight codebase. Pre-trained weights are provided in the `models/` directory for immediate use.

## 🛠️ Installation


1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/tennis-analyzer.git
   cd tennis-analyzer
   ```

2. **Set up a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 🎯 Usage

1. Place your input video in the `input_videos/` folder.
2. Update the `input_video_path` in `main.py` if necessary.
3. Run the analysis:
   ```bash
   python main.py
   ```
4. The processed video with overlays will be saved in the `ouput_videos/` directory.

## 📊 How it Works

1. **Detection:** The system uses YOLO models to detect players and the ball in every frame.
2. **Filtering:** Players are filtered based on their proximity to the detected court to avoid tracking spectators.
3. **Interpolation:** Ball positions are interpolated to fill in gaps where the ball was moving too fast for the detector.
4. **Physics Calculation:** Using the known dimensions of a tennis court, the system converts pixel movements into real-world speeds (km/h).
5. **Visualization:** A dashboard is drawn on the video to show real-time stats.

