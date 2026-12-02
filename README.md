# Badminton Stats

## Introduction

Analyze badminton players from a single phone video to map their movements, the shuttlecock's landing positions and shot speeds. A pretrained YOLO model detects players on court (the original baseline), a court homography turns pixels into meters, and a birdie tracker finds rallies, hits and landings. It is built for badminton: the court calibration is hardcoded for badminton.

## Output example

An output video from a short badminton match clip showing player detection

<img width="480" height="270" alt="readme_ex" src="https://github.com/user-attachments/assets/a9e699e3-8c3c-4e19-bfb2-316a0ebaf9ff" />

<img width="405" height="840" alt="court_map" src="https://github.com/user-attachments/assets/b1284cfc-ac94-47d2-afd7-2bac308805d7" />


## Features

| Feature                  | What you get                                                                     | File          |
| ------------------------ | -------------------------------------------------------------------------------- | ------------- |
| Player detection         | YOLOv5su via `cv2.dnn`, or HOG + SVM with `--detector hog`                       | `players.py`  |
| Court mapping            | 4 clicked corners → homography (pixels ↔ meters)                                 | `court.py`    |
| Spectator filtering      | Only people on or near the court are kept                                        | `players.py`  |
| Player tracking          | IDs (P1, P2 …), coasts through short occlusions                                  | `players.py`  |
| Player heatmap           | Where each player spends the most time, plus zone % (front/mid/rear, left/right) | `stats.py`    |
| Player speed             | Avg / max speed (mph) and distance covered                                       | `stats.py`    |
| Birdie tracking          | Deep: TrackNet. Classical: frame differencing + Kalman filter                    | `birdie.py`   |
| Birdie landing positions | Landing point (meters) of every rally + in/out call                              | `rally.py`    |
| Shot speed               | Average speed of every shot (mph)                                                | `rally.py`    |
| Evaluation               | IoU, precision, recall, AP, F1, landing / heatmap / speed error                  | `evaluate.py` |

## How to run on VS Code

1. Install requirements with `pip install -r requirements.txt`
2. Put your video in the same folder as `main.py`
3. Put the TrackNet weights in `weights/tracknet.onnx` (see **Weights** below).
4. Run `python main.py --video your_video.MOV` (works for mp4 files too). The first run also exports the player-detection model (`yolov5su.onnx`, `coco.names`).
5. A window opens on the first frame: click the 4 **INNER** court corners in this order: **far-left, far-right, near-right, near-left**, then press Enter. (refer to image below to see correct order to click) They are saved to `<video>_corners.json` so you only click once per video.
6. Results are saved in `output/<video name>/`.

<img width="486" height="924" alt="court_corners" src="https://github.com/user-attachments/assets/2048ef06-80ca-430b-84ee-749314f24697" />

(where bottom half of court is closest court to the camera)

CPU is used for this process. Personal expirements took around 2 hours for an 8 minute video. (other expirements with same inputs were greatly decreased with a better cpu)
Currently only badminton court functions correctly (hardcoded click points in `court.py`)

Useful options:

python main.py --video match.MOV --game singles # 2 players, singles in/out lines
python main.py --video match.MOV --nms 0.6 # keeps overlapping doubles players
python main.py --video match.MOV --reuse # skip detection, redo analysis only
python main.py --video match.MOV --corners "512,300 1410,302 1800,1010 120,1005" # no clicking (Colab)
python main.py --video match.MOV --detector hog --hog-svm weights/hog_svm.npy --birdie motion # classical player detector
python main.py --video match.MOV --birdie motion # classical shuttle tracker instead of TrackNet (much weaker)
python main.py --video match.MOV --tracknet-csv match_ball.csv # use a TrackNet CSV made elsewhere
python main.py --video match.MOV --no-video # results only, skip writing the annotated video

## Weights

- Deep
  - Ball/Birdie detector is a TrackNetV2 model.
  - We used pretrained weights from TrackNet originally for tennis and trained it further on a personal badminton dataset.
  - Download `tracknet.onnx` from **Releases** page and add it into `weights` folder.
- Classical
  - Hog + SVM trained also on personal images, weights provided in `weights folder`.
  - Only works with OpenCV 4
  - window size in `players.py` is strict

## How weights were made

- **TrackNet** A TrackNetV2 network, started from a pretrained tennis weights and trained it further on the TrackNet Badminton dataset. EXPORTED to ONNX
- **Hog + SVM** A linear SVM on HOG features, trained on our own player crops with hard-negative mining.
- **YOLOv5su** Pretrained and implemented for player detection. Auto exports to ONNX on first run.

## Output files (`output/<video>/`)

| File                             | Contents                                                                                       |
| -------------------------------- | ---------------------------------------------------------------------------------------------- |
| `output_<video>.mp4`             | Annotated video: court lines, player IDs + speed, birdie trail, shot speed, mini court map     |
| `court_map.png`                  | 2D court with player heatmap and landing dots labelled with speed (mph); green = in, red = out |
| `heatmap_P<n>.png`               | Heatmap for each player                                                                        |
| `stats.json`                     | Per-player stats (distance, speed, most-used zone), rallies, overall shot speed                |
| `rallies.csv`                    | One row per rally: landing x/y (m), in/out, final shot, who won the point                      |
| `shots.csv`                      | One row per shot: hitter, start/end (m), duration, speed (mph)                                 |
| `player_boxes.csv`, `birdie.csv` | Per-frame tracks (used by `evaluate.py`)                                                       |
| `detections.json`                | Cached detections so `--reuse` skips the slow model                                            |

Court coordinates are meters with the origin at the far-left corner; x goes across the court, y goes toward the camera, and the net is at y = 6.7 m (badminton).

(following items are analytical views for classical and deep approaches. Don't need to follow for your personal use)

## Classical vs deep

Our trained HOG+SVM is trained from our labeled dataset. Classical approach is faster compared to Deep approach.
Deep beats Classical on results.

### Shuttle (within 10px)

| Tracker                    | Video     | Precision | Recall | F1   |
| -------------------------- | --------- | --------- | ------ | ---- |
| Deep: TrackNet             | val       | 0.83      | 0.50   | 0.62 |
| Deep: TrackNet             | test      | 0.91      | 0.49   | 0.64 |
| Deep: TrackNet             | vid_final | 0.89      | 0.36   | 0.52 |
| Classical: motion + Kalman | val       | 0.17      | 0.38   | 0.23 |
| Classical: motion + Kalman | test      | 0.33      | 0.45   | 0.38 |
| Classical: motion + Kalman | vid_final | 0.10      | 0.55   | 0.17 |

### Players (IoU ≥ 50)

| Detector                 | Video     | Precision | Recall | AP50 | Mean IoU of matches |
| ------------------------ | --------- | --------- | ------ | ---- | ------------------- |
| Deep: YOLO               | val       | 0.58      | 0.76   | 0.56 | 0.89                |
| Deep: YOLO               | test      | 0.90      | 0.94   | 0.94 | 0.91                |
| Deep: YOLO               | vid_final | 0.56      | 0.71   | 0.55 | 0.90                |
| Classical: HOG, stock    | val       | 0.79      | 0.41   | 0.37 | 0.71                |
| Classical: HOG, stock    | test      | 0.77      | 0.36   | 0.35 | 0.72                |
| Classical: HOG + our SVM | val\*     | 0.35      | 0.69   | 0.51 | 0.71                |
| Classical: HOG + our SVM | test\*    | 0.62      | 0.70   | 0.66 | 0.74                |
| Classical: HOG + our SVM | vid_final | 0.35      | 0.62   | 0.54 | 0.74                |

"\* trained on frames from val and test, onlu unseen vid_final is a fair test for SVM"

(further work will aim to improve metrics)

- Players: Train your own SVM with hard-negative mining: python train_hog_svm.py --pos data/positives --neg data/negatives --out weights/hog_svm.npy, then --detector hog --hog-svm weights/hog_svm.npy.

- Birdie: --birdie motion (frame differencing + Kalman) vs --birdie yolo (a fine-tuned YOLO with a shuttlecock class) vs --birdie tracknet (TrackNet's CSV output: Frame,Visibility,X,Y). All three feed the same tracker, so the comparison is fair.

## Evaluation

Make ground-truth CSVs from your annotations, then:

```
python evaluate.py --results output/example_vid \
    --players-gt players_gt.csv --birdie-gt birdie_gt.csv \
    --landing-gt landing_gt.csv --speed-gt speed_gt.csv --corners example_vid_corners.json
```

| GT file          | Columns                                  |
| ---------------- | ---------------------------------------- |
| `players_gt.csv` | `frame,x,y,w,h`                          |
| `birdie_gt.csv`  | `frame,visibility,x,y`                   |
| `landing_gt.csv` | `frame,x_m,y_m`                          |
| `speed_gt.csv`   | `rally,shot,speed_mph` (hand-calculated) |

## Known issues

- Detection still misses players during heavy occlusion in doubles; the tracker coasts for up to 2 s, and `--nms 0.6` helps keep overlapping players.
- Shuttle speed is the **average horizontal speed** of a shot (distance between hitter and receiver/landing ÷ flight time). A single camera can't measure height, so this is lower than the peak speed a radar would show for smashes
- Player ID's don't stay consistent more ID's then players on court could be created
- Speed implemented but not evaluated

## Requirements

- Python 3
- `ultralytics`
- `opencv-python` (4.x)
- `numpy`
- `onnxruntime`
- `pillow`

## Citations

[1]: Raj, arjun and Wang, Lei and Gedeon, Tom TrackNetV4: Enhancing Fast Sports Object Tracking with Motion Attention Maps
