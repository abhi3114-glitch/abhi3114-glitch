# Factory Ladder Monitor

A Windows application for reviewing whether a worker is standing beside a ladder, climbing it, or paused on a rung. It accepts a video file, USB camera or RTSP feed. The operator defines the ladder and floor once for a fixed camera. The preview shows the selected worker and the current activity, and a CSV records state changes.

**Release status:** ready for a recorded-video demonstration and a supervised site pilot. The revised tracker reached 91.7% frame agreement on three labeled intervals in the firefighter demonstration. The paused-worker interval reached 76.4%, and a distant-camera challenge exposed missed climbs. Factory acceptance remains open. Use the existing factory safety procedures throughout the pilot.

## Test the firefighter recording

[Download the firefighter preview MP4](https://raw.githubusercontent.com/abhi3114-glitch/abhi3114-glitch/factory-ladder-monitor/examples/firefighter-preview.mp4) to see the full 48.5-second scene or try your own video player. This smaller copy is for viewing. The benchmark uses the original 1080p recording.

[Download the project with the original recording](https://github.com/abhi3114-glitch/abhi3114-glitch/archive/refs/heads/factory-ladder-monitor.zip), extract it, and follow **Run from the source distribution** below. After setup, double-click **Test_Firefighter_Video.cmd**. It restores the original MP4 from two files included in the checkout, checks its SHA-256, and opens the monitor with the same ladder calibration used in the benchmark. No camera or separate video download is required.

Watch the worker stand beside the ladder (3�26 s), climb (29�34 s) and pause on a rung (36�48 s). The original file is saved at `examples/firefighter.mp4`. If you already have the portable Windows package, drag that restored file onto its firefighter launcher.

## Run the Windows review package

1. Extract the entire Windows ZIP to a writable folder on a 64-bit Windows machine. Keep the runtime and models folders beside the launchers. The portable package includes Python and model weights and can run offline.
2. For the original firefighter recording, drag the original MP4 from your computer onto **Test_Firefighter_Video.cmd**. This loads the framing used for the reported results. For another video, drag the file onto **Start_Monitor.cmd**, draw a rectangle around the ladder with its lower edge at floor level, then confirm with Enter.
3. Observe the label through a complete sequence. In the firefighter recording, compare the worker standing at ground level at 3–26 seconds, ascending at 29–34 seconds and remaining on the ladder at 36–48 seconds. The helper at the base makes this a useful tracking test.
4. Press Q to end the preview. The file launcher writes changes to logs/file-events.csv. The firefighter launcher writes logs/firefighter-events.csv. Use the original recording for inference. Running the detector on a previously annotated replay feeds old labels and drawings back into the detector.

## Run from the source distribution

Use 64-bit Python 3.12. The Windows launchers expect the interpreter in runtime/python.exe. With a standard virtual environment, use the command-line entry points instead. Run these PowerShell commands from the project root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe fetch_models.py
.\.venv\Scripts\python.exe check_install.py
.\.venv\Scripts\python.exe examples/restore_video.py
.\.venv\Scripts\python.exe monitor.py --source examples/firefighter.mp4 --config firefighter_test.json --detail
```

Model acquisition requires internet access on the first run if the weights are absent. Existing files are verified by SHA-256. The detector uses OpenCV Zoo YOLOX and the pose estimator uses Google MediaPipe Pose Landmarker Lite. The release uses pretrained weights. The improvements in this release are in worker selection and temporal tracking. The YOLOX redistribution notice is under models/.

## Live camera setup

Mount the camera where the full ladder, base and worker's feet are visible throughout an ascent. Leave stationary textured background beside the ladder. Double-click Start_Monitor.cmd with no arguments. It checks the installation and opens camera 0. Follow the selection prompt. The program saves the zone, floor and a background reference in site.json. Recalibrate whenever the ladder or camera moves.

```powershell
.\runtime\python.exe monitor.py --source 0 --calibrate site.json
.\runtime\python.exe monitor.py --source 0 --config site.json --detail --log camera-events.csv
```

For another USB camera, set the LADDER_CAMERA environment variable to its device index before launching. For RTSP, set LADDER_CAMERA to stream and supply the endpoint in LADDER_STREAM_URL through the operator's environment. Keep credentials and site footage outside version control. Use Run_Unattended.cmd for headless supervision after interactive calibration. Run one worker per camera. The supervisor restarts a stalled or failed capture process. Confirm camera permissions, reconnection and sustained throughput on the installation PC.

## Interpret the labels

| Output | Meaning for the operator |
| --- | --- |
| STANDING_NEAR | The selected worker appears at floor level beside the configured ladder. |
| CLIMBING | Movement of the selected worker is consistent with an ascent or descent. Both directions use the same label. |
| ON_LADDER | The selected worker appears elevated and relatively stationary. |
| AWAY | The tracked person is outside the configured ladder area. |
| NO_PERSON | The tracker lacks a usable person observation. A worker can still be present. |
| VIEW_UNVERIFIED | The background no longer matches the calibrated camera view. Check the mount, obstructions and lighting. |

The monitor produces one activity label per frame. In scenes with several workers, inspect the selected worker overlay. It does not produce a simultaneous activity report for everyone. A saved camera calibration permits background verification. Selecting a region on a recording or using the firefighter preset runs without a saved background reference.

## How the classification works

OpenCV decodes the input. MediaPipe estimates body landmarks. In detail mode with a configured floor, an independent YOLOX person detector locates workers and tracks the selected box over time. The tracker uses the ladder region, floor clearance and recent person locations to maintain identity. Motion of background features helps estimate camera movement. Relative worker motion and recent activity distinguish movement on the ladder from an elevated pause. Occlusion, distant workers, cuts and two people crossing the same region can interrupt tracking.

## Measured results

Frame agreement is the number of frames with the expected label divided by all frames in that labeled interval. Times below are start-inclusive and end-exclusive. Unlabeled transitions do not contribute. Consecutive frames share a scene and cannot be treated as independent trials.

| Recording and interval | Expected | Correct frames | Agreement |
| --- | --- | ---: | ---: |
| Firefighter, 3–26 s | Standing near | 690 / 690 | 100.0% |
| Firefighter, 29–34 s | Climbing | 135 / 150 | 90.0% |
| Firefighter, 36–48 s | Paused on ladder | 275 / 360 | 76.4% |
| **Firefighter, pooled** | **Three intervals** | **1,100 / 1,200** | **91.7%** |
| Second short, 0–4.5 s | Ground activity classified as standing near | 134 / 135 | 99.3% |
| Second short, 5.4–7.5 s | Climbing up | 63 / 63 | 100.0% |
| Second short, 8.1–10.2 s | Climbing down | 63 / 63 | 100.0% |
| Wide shot, 550–558 s | Climbing | 86 / 240 | 35.8% |
| Wide shot, 595–603 s | Climbing | 126 / 240 | 52.5% |

The previous release matched 1,011 of the same 1,200 firefighter frames (84.3%), including 49 of 150 ascent frames. Standing accounts for over half the scored footage. Giving the three states equal weight yields 88.8% for the revised firefighter result. The two wide-shot intervals come from one additional recording. No labeled factory-camera recording was available. The machine-readable interval results are in benchmark.json.

## Site acceptance and reproducibility

1. Collect constant-frame-rate clips from the final camera position. Include standing at least ten seconds, walking past, ascending, pausing and descending. Include workers in the clothing and lighting expected on shift. Set aside separate recordings before making adjustments.
2. Copy footage.example.json to footage.json. Replace the filenames and intervals with labels determined from the original recordings. Supply nonoverlapping intervals in seconds in chronological order. A single manifest can cover multiple clips.
3. Run the commands below. Use a fresh report filename. For the source setup, substitute the virtual environment interpreter.

```powershell
.\runtime\python.exe -m unittest discover -s . -v
.\runtime\python.exe check_install.py
.\runtime\python.exe validate_site.py footage.json --detail --config site.json --report site-results.json
```

The validator requires full interval coverage, at least 90% agreement in each interval and at least 15 processed frames per second. Climbing must be detected within one second. Standing and walk-past intervals permit zero climbing frames. Exit code 0 means all checks pass, 1 means a criterion failed and 2 indicates invalid input or a runtime error. Review every failed interval against its original video. Log live uptime and reconnection separately.

## Export, troubleshoot and maintain

To save an annotated replay without opening a window, use a new output path:

```powershell
.\runtime\python.exe monitor.py --source input.mp4 --config firefighter_test.json --detail --no-display --save reviewed.mp4 --log review-events.csv
```

| Symptom | What to check |
| --- | --- |
| A climber is labeled standing | Verify floor placement, visible feet and the selected worker box. Replay the same section with detail mode enabled. |
| A helper becomes the selected worker | Check whether the two boxes overlap or the climber becomes small or occluded. Record the interval as a tracking failure during acceptance. |
| Frequent VIEW_UNVERIFIED | Inspect the background, mount and ladder position. Recalibrate against the actual installation after correcting the view. |
| Capture fails | Open the file separately or confirm the camera index, access permission and RTSP reachability from the same machine. |
| Model verification fails | Run fetch_models.py from the source distribution or restore the models folder from the Windows package. |
| Source installation places Python under .venv | Use .venv/Scripts/python.exe with the command-line examples. The batch launchers are for the portable package. |

| File | Responsibility |
| --- | --- |
| monitor.py | Input, calibration, model inference, overlay, event logging and video export |
| worker_track.py | Person detection, target continuity and motion measurement |
| classifier.py | Activity decisions from pose history |
| camera_view.py | Background calibration and view verification |
| supervise.py | Headless worker monitoring and restart |
| validate_site.py | Labeled interval scoring and acceptance checks |
| check_install.py | Detector load and end-to-end capture, inference, encoding and logging checks |
| test_*.py | Automated regression tests |

Upstream model sources: [OpenCV Zoo YOLOX](https://huggingface.co/opencv/opencv_zoo/tree/main/models/object_detection_yolox) and [Google MediaPipe Pose Landmarker](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task).
