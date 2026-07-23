#!/usr/bin/env python3
"""
robot_test.py

Integrated hardware diagnostic: HC-SR04 sonar, all 6 servos on the
PCA9685 (channels 0 to 5), a USB camera for still capture, and audio
playback through mpg123.

Movement is interpolated rather than snapped: every move_smooth() call
eases the servo from its current angle into the target angle over a
short duration (based on each joint's speed_deg_s in servo_config.py).

Camera: capture_photo() grabs one frame from the USB camera and saves
it to the captures/ folder with a timestamped filename.

Sound: play_sound() plays buddha_sound.mp3 (expected next to this
script) in the background via mpg123, so it does not block the sonar
loop while it plays. It starts AUDIO_DELAY_SECONDS after the greet
movement/photo, not immediately.

Both the photo and the sound fire together, right after the statue
finishes moving toward a nearby visitor, throttled by GREET_COOLDOWN
so they do not restart on every loop tick while someone lingers close.

Waist/arm coupling: any time the waist (channel 5) moves, for any
reason, both arms lift ARM_LIFT_DEG above their own home position
right after. This is enforced inside move_smooth() itself, so it is
unconditional, it also fires during home_all() and sweep_all(), not
only during the reactive loop.

Joint map (see servo_config.py for the authoritative limits/speeds):
    0: head          (+/- 30 deg)
    1: left_arm      (+/- 15 deg)
    2: left_forearm  (+/- 15 deg)
    3: right_arm     (+/- 15 deg)
    4: right_hand    (+/- 45 deg)
    5: waist         (+/- 50 deg)

Requires:
    pip install adafruit-circuitpython-servokit gpiozero opencv-python-headless
    sudo apt install -y mpg123
"""

import math
import os
import subprocess
import time
from datetime import datetime

import cv2
from gpiozero import DistanceSensor
from adafruit_servokit import ServoKit
from servo_config import SERVO_MAP

# --- Servo / sonar setup ---
# ServoKit talks to the PCA9685 over I2C (address 0x40) and defaults
# to a 50Hz PWM frequency, correct for standard hobby servos like the MG90S.
kit = ServoKit(channels=16)

sonar = DistanceSensor(echo=24, trigger=23, max_distance=2.0)

# Tracks each joint's last commanded angle in software, since that is
# what move_smooth() needs to know where to interpolate from. Filled
# in as soon as home_all() runs.
current_angle = {}

# Interpolation resolution: how many small steps make up one move_smooth()
# call. Higher is smoother but sends more I2C writes per move; 40 is a
# good middle ground for 6 channels running one at a time.
INTERP_STEPS = 40
MIN_MOVE_DURATION = 0.15  # seconds, floor so tiny moves are not instant jumps

# Waist/arm coupling: every time the waist (channel 5) moves, for any
# reason, both arms lift a fixed amount above their own home position
# as an accompanying gesture. This is enforced inside move_smooth()
# itself, so it applies universally, homing, the diagnostic sweep,
# and the reactive loop all trigger it, not just one code path.
WAIST_CHANNEL = 5
LEFT_ARM_CHANNEL = 1
RIGHT_ARM_CHANNEL = 3
ARM_LIFT_DEG = 5

# Pause between the greet movement/photo finishing and the audio
# starting, so the sound doesn't land right on top of the motion.
AUDIO_DELAY_SECONDS = 1.0

# --- Camera setup ---
# Index 0 is usually the first (and only) USB camera on a Pi. If this
# picks the wrong device, run `ls /dev/video*` and try index 1, 2, etc.
CAMERA_INDEX = 0
PHOTO_DIR = "captures"
os.makedirs(PHOTO_DIR, exist_ok=True)
_camera = None

# --- Sound setup ---
# Resolved relative to this script's own folder, not the current working
# directory, so it still finds the file if the script is launched from
# somewhere else (cron, a systemd service, etc).
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SOUND_FILE = os.path.join(SCRIPT_DIR, "buddha_sound.mp3")
_sound_process = None

# --- Shared greet throttle (covers both photo and sound) ---
GREET_COOLDOWN = 5.0  # minimum seconds between automatic greet reactions
_last_greet_time = 0.0


def move_smooth(channel: int, target_angle: float, reason: str = ""):
    """
    Ease a servo from its current angle to target_angle, instead of
    snapping directly there. Duration is derived from the joint's
    configured speed_deg_s, so a big move takes proportionally longer
    than a small one, and each joint respects its own configured speed.
    """
    cfg = SERVO_MAP[channel]
    start_angle = current_angle.get(channel, cfg["home"])
    target_clamped = max(cfg["min_angle"], min(cfg["max_angle"], target_angle))

    note = f" ({reason})" if reason else ""
    delta = target_clamped - start_angle
    duration = max(MIN_MOVE_DURATION, abs(delta) / cfg["speed_deg_s"])

    print(
        f"  -> {cfg['description']} (ch {channel}): easing {start_angle:.0f}° -> "
        f"{target_clamped:.0f}° over {duration:.2f}s{note}"
    )
    if target_clamped != target_angle:
        print(
            f"     [clamped from {target_angle}°, joint limit is "
            f"{cfg['min_angle']}° to {cfg['max_angle']}°]"
        )

    if delta != 0:
        delay = duration / INTERP_STEPS
        for i in range(1, INTERP_STEPS + 1):
            t = i / INTERP_STEPS
            # Ease-in/ease-out (cosine S-curve): starts slow, speeds up
            # through the middle of the move, slows down into the stop.
            eased_t = 0.5 - 0.5 * math.cos(math.pi * t)
            angle = start_angle + delta * eased_t
            kit.servo[channel].angle = angle
            time.sleep(delay)

    current_angle[channel] = target_clamped

    # Waist/arm coupling: any time the waist moves, lift both arms
    # ARM_LIFT_DEG above their own home position right after. This
    # fires from every caller of move_smooth(WAIST_CHANNEL, ...),
    # including home_all() and sweep_all(), not only the reactive
    # loop, since the rule is "whenever the waist moves", not "only
    # when reacting to a visitor".
    if channel == WAIST_CHANNEL:
        lift_target_left = SERVO_MAP[LEFT_ARM_CHANNEL]["home"] + ARM_LIFT_DEG
        lift_target_right = SERVO_MAP[RIGHT_ARM_CHANNEL]["home"] + ARM_LIFT_DEG
        move_smooth(LEFT_ARM_CHANNEL, lift_target_left, reason="lifted with waist movement")
        move_smooth(RIGHT_ARM_CHANNEL, lift_target_right, reason="lifted with waist movement")


def home_all():
    """Ease every configured servo to its home position, one at a time."""
    print("\n=== Homing all 6 joints ===")
    for ch, cfg in SERVO_MAP.items():
        move_smooth(ch, cfg["home"], reason="returning to home")
    print("All joints at home position.\n")


def sweep_all():
    """
    Diagnostic sweep, one channel at a time (not simultaneously).
    Each joint eases to its max limit, then its min limit, then back
    home, so you can visually confirm the full safe range moves
    smoothly and without straining at either end.
    """
    print("=== Starting full joint sweep (one channel at a time) ===")
    for ch, cfg in SERVO_MAP.items():
        print(
            f"\nChannel {ch}: {cfg['description']} "
            f"-> full range {cfg['min_angle']}° to {cfg['max_angle']}° "
            f"(+/- {cfg['limit_deg']}° around {cfg['home']}° home)"
        )
        move_smooth(ch, cfg["max_angle"], reason="sweeping to upper limit")
        time.sleep(0.2)
        move_smooth(ch, cfg["min_angle"], reason="sweeping to lower limit")
        time.sleep(0.2)
        move_smooth(ch, cfg["home"], reason="sweep complete, returning home")
        time.sleep(0.2)
    print("\n=== Sweep finished. All joints verified individually. ===\n")


def open_camera():
    """
    Open the USB camera once and keep it open for reuse, since
    re-opening it on every capture adds noticeable delay. cv2.CAP_V4L2
    is specified explicitly since it is the reliable backend for USB
    cameras on Raspberry Pi OS.
    """
    global _camera
    if _camera is not None and _camera.isOpened():
        return _camera

    print(f"Opening USB camera (index {CAMERA_INDEX})...")
    _camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)

    if not _camera.isOpened():
        print(
            f"  -> Could not open camera at index {CAMERA_INDEX}. "
            f"Run `ls /dev/video*` on the Pi and try a different index."
        )
        _camera = None
        return None

    # Many USB webcams return a stale or dark buffered frame on the
    # very first read after opening; discard a few to let exposure
    # and auto white balance settle before anything gets saved.
    for _ in range(5):
        _camera.read()

    print("  -> Camera opened and warmed up.")
    return _camera


def capture_photo(reason: str = ""):
    """
    Grab one frame from the USB camera and save it to captures/ with a
    timestamped filename. Returns the saved path, or None if the
    camera is unavailable or the frame read failed.
    """
    cam = open_camera()
    if cam is None:
        return None

    ok, frame = cam.read()
    if not ok:
        print("  -> Camera read failed (no frame returned).")
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(PHOTO_DIR, f"capture_{timestamp}.jpg")
    cv2.imwrite(filename, frame)

    note = f" ({reason})" if reason else ""
    print(f"  -> Photo saved: {filename}{note}")
    return filename


def close_camera():
    """Release the camera device so other processes can use it afterward."""
    global _camera
    if _camera is not None:
        _camera.release()
        _camera = None
        print("Camera released.")


def play_sound(reason: str = ""):
    """
    Play buddha_sound.mp3 in the background via mpg123. Runs as a
    separate process (not a blocking call), so the sonar loop keeps
    reading distance and moving servos while the audio plays. Skips
    starting a new playback if the previous one is still going, so
    repeated triggers don't stack overlapping audio.
    """
    global _sound_process

    if not os.path.exists(SOUND_FILE):
        print(f"  -> Sound file not found: {SOUND_FILE}")
        return

    if _sound_process is not None and _sound_process.poll() is None:
        print("  -> Skipping sound, previous playback still running")
        return

    note = f" ({reason})" if reason else ""
    print(f"  -> Playing {os.path.basename(SOUND_FILE)}{note}")
    _sound_process = subprocess.Popen(
        ["mpg123", "-q", SOUND_FILE],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def stop_sound():
    """Stop any in-progress playback, used during shutdown cleanup."""
    global _sound_process
    if _sound_process is not None and _sound_process.poll() is None:
        _sound_process.terminate()
        print("Sound playback stopped.")
    _sound_process = None


def reactive_loop():
    """
    Sonar-reactive behavior, using eased motion for every transition:

    - Close range (<30cm): head and waist ease toward the visitor.
      Once that movement finishes, a photo is taken and buddha_sound.mp3
      plays, together, at most once every GREET_COOLDOWN seconds, so
      the greeting does not restart on every loop tick while someone
      stands there.
    - Far range (>100cm): head and waist ease back, as if relaxing
      since no one is close.
    - Mid range: everything eases back to a neutral home stance.

    Arms, forearms, and hand are left at home in this loop; wire them
    in once you've decided on a specific gesture behavior.
    """
    global _last_greet_time

    print("=== Entering sonar-reactive loop (Ctrl+C to stop) ===")
    try:
        while True:
            distance_cm = sonar.distance * 100

            if distance_cm < 30:
                print(f"\nDistance: {distance_cm:.1f} cm -> visitor is close")
                move_smooth(0, SERVO_MAP[0]["home"] - 25, reason="turning toward visitor")
                move_smooth(5, SERVO_MAP[5]["home"] - 25, reason="leaning in")

                # Both fire together, only after the movement above has
                # finished, and only once per cooldown window.
                now = time.time()
                if now - _last_greet_time > GREET_COOLDOWN:
                    capture_photo(reason="visitor detected close")
                    time.sleep(AUDIO_DELAY_SECONDS)
                    play_sound(reason="greeting visitor")
                    _last_greet_time = now
                else:
                    wait = GREET_COOLDOWN - (now - _last_greet_time)
                    print(f"  -> Skipping greet (photo + sound), cooldown active ({wait:.1f}s remaining)")

            elif distance_cm > 100:
                print(f"\nDistance: {distance_cm:.1f} cm -> no one nearby")
                move_smooth(0, SERVO_MAP[0]["home"] + 25, reason="turning away, idle")
                move_smooth(5, SERVO_MAP[5]["home"] + 25, reason="leaning back, idle")
            else:
                print(f"\nDistance: {distance_cm:.1f} cm -> neutral range")
                move_smooth(0, SERVO_MAP[0]["home"], reason="neutral stance")
                move_smooth(5, SERVO_MAP[5]["home"], reason="neutral stance")

            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\nStopping reactive loop (Ctrl+C received).")
        home_all()
        close_camera()
        stop_sound()


if __name__ == "__main__":
    home_all()
    capture_photo(reason="startup camera check")
    sweep_all()
    reactive_loop()