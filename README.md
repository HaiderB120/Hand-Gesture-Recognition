# AeroDesk

Control your desktop with hand gestures and a webcam. Pinch your thumb and index finger together to grab a window, move your hand to drag it, then open your fingers to let go. You can also teach AeroDesk your own gestures and assign them to shortcuts.

[Try it locally](#try-it-locally) · [Add a gesture](#add-a-gesture) · [How it works](#how-it-works)

| Recognizing a custom gesture | Dragging with a pinch |
| :---: | :---: |
| ![AeroDesk tracking a peace sign and displaying the closest gesture match](https://github.com/user-attachments/assets/9321402c-b758-4b0d-bee6-323f4864604a) | ![Live hand landmarks with the pinch ratio and drag indicator turned on](https://github.com/user-attachments/assets/f5befbf4-4711-4402-91a9-6100be509ac9) |

## Why I built it

I built AeroDesk during my undergraduate studies to explore how it would feel to interact with a computer using just my hands. One detail I cared about was when to let go of an object. If the camera picked up a small change in the distance between my fingers, I didn't want the window to drop halfway through a drag.

I gave the pinch separate thresholds for grabbing and releasing. Once you pick something up, you have to open your fingers a little farther to put it down. That leaves room for small movements while you drag.

## Try it locally

These instructions use **Windows, Git Bash, Python 3.12 (64-bit)** and a webcam. Run the commands from the repository root after cloning.

```bash
git clone https://github.com/HaiderB120/Hand-Gesture-Recognition.git
cd Hand-Gesture-Recognition
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install "mediapipe==0.10.21" "opencv-contrib-python==4.10.0.84" "numpy<2" Flask PyAutoGUI Pillow
```

This installs the packages used by the desktop controls and the web app. The recognizer uses MediaPipe's `mp.solutions.hands` API. The web app also needs Flask, which is missing from the current `requirements.txt`.

### First run

> [!IMPORTANT]
> AeroDesk sends real mouse and keyboard input to the active desktop. The included **fist** gesture saves a screenshot to the working directory and can repeat every five seconds. Start with a blank window and keep sensitive content off screen. The runtime disables PyAutoGUI's corner fail-safe.

```bash
python app_run.py
```

1. Hold one hand in view. The preview shows the tracked landmarks and the closest gesture match.
2. To try dragging, pinch over a window's title bar, move your hand and open your fingers. The preview shows **Drag: ON** while the mouse button is held.
3. To try the included gesture, make a fist briefly. Look for a file named `gesture_screenshot_YYYYMMDD_HHMMSS.png` in the project folder.
4. Release the pinch, focus the **Gesture Runtime** window and press **Q** to quit.

## Add a gesture

Stop the recognizer so the training window can use the webcam. From the same terminal, start the local web app.

```bash
python webapp/app.py
```

Open [localhost:5000](http://127.0.0.1:5000/) and select **Map Gesture**.

![AeroDesk dashboard with shortcuts to map a gesture or open the library](https://github.com/user-attachments/assets/e590fb41-bf82-41b6-9eba-533967c6c894)

1. Give the gesture a name, such as `peace_sign`. Choose an action, such as `new_tab`, and select **Train Gesture**.
2. In the camera window, hold the pose and press **Space** once per sample. Try about 40 samples, varying your hand's position and angle slightly.
3. Press **Enter** to finish. Select **Open Library** on the dashboard to review the saved gestures or delete one.
4. Stop the web app with **Ctrl+C** in the terminal and run `python app_run.py` again. The recognizer loads the updated gestures at startup.

You can map a gesture to taking a screenshot, opening or closing a tab, reloading a page, opening a new window, or scrolling up or down.

<details>
<summary>See the training workflow</summary>

| Choose an action | Capture samples |
| :---: | :---: |
| ![Form for naming a gesture and choosing its desktop action](https://github.com/user-attachments/assets/7e3ea1a0-ab50-4bf2-996b-bc2612bce25e) | ![Camera window showing a tracked hand and sample count](https://github.com/user-attachments/assets/bc372142-8692-40ad-bac0-47e57fa430f3) |

![Saved gestures and their assigned actions in the gesture library](https://github.com/user-attachments/assets/b60cb961-2290-44aa-8b68-ceff46f61004)

</details>

## How it works

### Custom gestures

[OpenCV and MediaPipe](src_version_2/recognizer.py) track 21 landmarks on one hand. AeroDesk [centers the points on the wrist](src_version_2/features.py) and scales them by the distance from the wrist to the base of the middle finger. This gives each pose 42 coordinates and helps the same pose match at different distances from the camera.

The [gesture library](src_version_2/gesture_db.py) stores the samples in `gestures.json` and averages them into one template per gesture at startup. Each frame, the recognizer compares the current pose with each template using cosine similarity. The closest match triggers its [assigned action](src_version_2/actions.py) at a score of **0.92** or higher, with a **five-second cooldown** per gesture.

### Pinch and drag

The [drag controls](src_version_2/recognizer.py) use the distance between the thumb and index fingertips divided by hand size. Pinching works without recording a custom pinch gesture.

| Behavior | How the recognizer decides |
| --- | --- |
| Grab | The fingertip distance ratio stays at or below 0.18 for three consecutive frames. |
| Move | The cursor follows the index fingertip with exponential smoothing and a four-pixel dead zone to reduce jitter. |
| Release | The ratio reaches 0.22 or higher for three consecutive frames, or tracking loses the hand for two frames. |

To use only custom gestures, set `"pinch_drag_enabled": false` in [config.json](config.json) and restart the recognizer.

## Troubleshooting

- **The webcam won't open.** Close other camera apps. Both training and recognition use camera index `0` and need separate turns with the webcam.
- **The recognizer reports no templates.** Run the [web app](webapp/app.py) and save at least one gesture with samples. Launch both programs from the repository root so they read the same `gestures.json`.
- **A shortcut fires unexpectedly.** Check the gesture name and score in the preview. Try poses with more distinct finger positions. Holding a pose past its cooldown can trigger the action again.

## Citation

Baig, H. (2025). *[AeroDesk: Real-Time Hand Gesture Recognition for Desktop Interaction](https://github.com/HaiderB120/Hand-Gesture-Recognition)*.
