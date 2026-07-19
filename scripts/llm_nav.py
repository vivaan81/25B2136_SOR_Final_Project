#!/usr/bin/env python3
"""
LLM Navigation node — plain-English commands → Nav2 goal.

Pipeline:
  text topic/input → ollama LLM → NavigateToPose action

Usage
─────
  ros2 run diff_drive_robot llm_nav.py

Deps:
  ollama must be running: `ollama serve`
"""

import json
import math
import os
import re
import threading
import time
import urllib.request
import urllib.error

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.duration import Duration
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from nav2_msgs.action import NavigateToPose
from action_msgs.msg import GoalStatus

try:
    from tf2_ros import Buffer, TransformListener
except ImportError:
    Buffer = None
    TransformListener = None


# ── helpers — do not modify ───────────────────────────────────────────────────

def _load_locations(share_dir: str) -> dict:
    candidates = [
        os.path.join(share_dir, 'config', 'locations.yaml'),
        os.path.join(os.path.expanduser('~'), 'rosnav', 'locations.yaml'),
    ]
    try:
        import yaml
    except ImportError:
        return {}
    for p in candidates:
        if os.path.isfile(p):
            with open(p) as f:
                data = yaml.safe_load(f) or {}
            return data.get('locations', {})
    return {}


def _yaw_to_quat(yaw_deg: float):
    yaw = math.radians(yaw_deg)
    return math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def _parse_coords_direct(text: str) -> dict | None:
    text = text.strip()
    coords_match = re.search(
        r'\bx\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)\b.*?\by\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)\b',
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if coords_match:
        x = float(coords_match.group(1))
        y = float(coords_match.group(2))
        yaw = None  # None = no explicit orientation → planner chooses freely
        yaw_match = re.search(r'\byaw\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)\b', text, re.IGNORECASE)
        if yaw_match:
            yaw = float(yaw_match.group(1))
        return {"action": "go", "x": x, "y": y, "yaw": yaw}
    return None


def _parse_location_direct(text: str, locations: dict) -> dict | None:
    text_lower = text.lower()
    for name in locations:
        if re.search(rf'\b{re.escape(name.lower())}\b', text_lower):
            return {"action": "go", "location": name}
    return None


# ── TODO 1 — System prompt ────────────────────────────────────────────────────

# Define _SYSTEM as a module-level string that will be used by _parse_command().
#
# The prompt must instruct the LLM to return ONLY a JSON object — no preamble,
# no explanation, no markdown. It should handle four cases:
#   - Go to a named location  → {"action":"go","location":"<name>"}
#   - Go to coordinates       → {"action":"go","x":<float>,"y":<float>,"yaw":0.0}
#   - Stop                    → {"action":"stop"}
#   - Anything else           → {"action":"unknown","reason":"<why>"}
#
# The prompt receives two format placeholders at call time:
#   {locations} — comma-separated list of known location names
#   {command}   — the raw text the user typed
#
# Include at least two examples so the model has concrete output patterns to
# follow. The quality of your prompt directly determines whether the LLM
# returns clean JSON or unparseable text — experiment with it.

_SYSTEM = """You are a robot navigation assistant. Your task is to convert the user's natural language command into a JSON object.
Return ONLY a valid JSON object with no extra text, comments, or markdown.

Known locations: {locations}

You can handle these actions:
1. Go to raw coordinates. Use action "go" and provide "x" and "y". Only include "yaw" (degrees) if the user explicitly specifies a heading or orientation.
2. Go to a named location. Use action "go" and provide "location".
3. Stop. Use action "stop".
4. Anything else. Use action "unknown" and provide a "reason".

Examples:
User: "x 2.5 y 1.2"
{{"action":"go","x":2.5,"y":1.2}}

User: "go to x 1.0 y 2.0 facing north"
{{"action":"go","x":1.0,"y":2.0,"yaw":90.0}}

User: "go to hallway"
{{"action":"go","location":"hallway"}}

User: "stop"
{{"action":"stop"}}

User: "Sing a song for me"
{{"action":"unknown","reason":"I can only handle navigation commands."}}

User: "{command}"
"""


# ── TODO 2 — Ollama API call ──────────────────────────────────────────────────

def call_ollama(model: str, prompt: str, base_url: str = 'http://localhost:11434') -> str:
    """
    Send a completion request to a locally running Ollama instance and return
    the model's response string.

    Endpoint: POST {base_url}/api/generate
    Request body (JSON):
      model   — the model name (e.g. "tinyllama")
      prompt  — the full prompt string
      stream  — False (we want a single complete response, not a stream)
      format  — "json" (instructs Ollama to constrain output to valid JSON)

    The response body is JSON. The model's text is in response["response"].
    Return that string.
    """
    url = f"{base_url}/api/generate"
    data = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json"
    }).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as response:
        resp_data = json.loads(response.read().decode('utf-8'))
        return resp_data.get("response", "")


# ── TODO 3 — JSON extraction ──────────────────────────────────────────────────

def _extract_json(text: str) -> dict | None:
    """
    LLMs often wrap their JSON in prose or markdown. This function defensively
    extracts the first {...} block from the raw output string and parses it.

    Return the parsed dict if a valid JSON object is found, None otherwise.
    """
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


# ── ROS node ──────────────────────────────────────────────────────────────────

class LLMNavigator(Node):
    def __init__(self):
        super().__init__('llm_navigator')

        try:
            self.declare_parameter('use_sim_time', False)
        except rclpy.exceptions.ParameterAlreadyDeclaredException:
            pass
        self.declare_parameter('ollama_model', 'tinyllama')
        self.declare_parameter('ollama_url',   'http://localhost:11434')
        self.declare_parameter('nav_action',   'navigate_to_pose')
        self.declare_parameter('frame_id',     'map')
        self.declare_parameter('base_frame',    'base_link')

        g = self.get_parameter
        self._use_sim_time = g('use_sim_time').value
        self._ollama_model = g('ollama_model').value
        self._ollama_url   = g('ollama_url').value
        self._frame_id     = g('frame_id').value
        self._base_frame   = g('base_frame').value
        self.get_logger().info(f'use_sim_time={self._use_sim_time}')
        self.get_logger().info(f'goal frame={self._frame_id}, base frame={self._base_frame}')

        try:
            from ament_index_python.packages import get_package_share_directory
            share = get_package_share_directory('diff_drive_robot')
        except Exception:
            share = os.path.join(
                os.path.expanduser('~'), 'rosnav', 'src', 'diff_drive_robot-main')
        self._locations = _load_locations(share)
        self.get_logger().info(f'Loaded locations: {list(self._locations.keys())}')

        self._nav_client = ActionClient(self, NavigateToPose, g('nav_action').value)

        self.create_subscription(String, '/llm_nav/command', self._text_cmd_cb, 10)

        self._current_pose: tuple[float, float] | None = None
        self._current_pose_source: str | None = None
        self._goal_xy: tuple[float, float] | None = None
        self._nav_start_time: float | None = None
        self._recovery_count = 0

        pose_qos = QoSProfile(depth=10)
        pose_qos.reliability = ReliabilityPolicy.RELIABLE

        self.create_subscription(
            PoseWithCovarianceStamped, '/amcl_pose', self._amcl_cb, pose_qos)
        self.create_subscription(
            PoseWithCovarianceStamped, '/pose', self._pose_cb, pose_qos)
        # Fallback: use /odom so _current_pose is populated even when
        # amcl_pose and /pose are silent (which they are in SLAM mode).
        self.create_subscription(
            Odometry, '/odom', self._odom_cb, 10)

        if Buffer is not None and TransformListener is not None:
            self._tf_buffer = Buffer(cache_time=Duration(seconds=30.0))
            self._tf_listener = TransformListener(self._tf_buffer, self)
        else:
            self._tf_buffer = None
            self._tf_listener = None
            self.get_logger().warn('tf2_ros is unavailable: cannot verify map->base_link transform before sending goals.')

        self._busy = False
        self._busy_lock = threading.Lock()

        self.get_logger().info(f'LLM nav ready.  ollama={self._ollama_model}')
        self.get_logger().info('Type a command in this terminal or publish to /llm_nav/command')

    # ── LLM parse — do not modify ─────────────────────────────────────────────

    def _parse_command(self, text: str) -> dict | None:
        # Try a simple direct parse first for coordinate commands and known names.
        direct = _parse_coords_direct(text)
        if direct is not None:
            return direct

        direct = _parse_location_direct(text, self._locations)
        if direct is not None:
            return direct

        location_list = ', '.join(sorted(self._locations.keys())) if self._locations else 'none'
        prompt = _SYSTEM.format(locations=location_list, command=text)
        try:
            raw = call_ollama(self._ollama_model, prompt, self._ollama_url)
        except (urllib.error.URLError, TimeoutError) as e:
            self.get_logger().error(f'ollama error: {e}')
            return None
        parsed = _extract_json(raw)
        if parsed is None:
            self.get_logger().error(f'LLM returned unparseable: {raw[:200]}')
        return parsed

    # ── TODO 4 — Goal resolution ──────────────────────────────────────────────

    def _resolve_goal(self, parsed: dict) -> tuple[float, float, float | None] | None:
        """
        Convert the LLM's parsed JSON into an (x, y, yaw_deg) tuple.

        The parsed dict will have one of these shapes:
          {"action": "stop"}
          {"action": "unknown", "reason": "..."}
          {"action": "go", "location": "<name>"}
          {"action": "go", "x": <float>, "y": <float>, "yaw": <float>}

        For "stop": cancel all goals via self._nav_client and return None.
        For "unknown" or unrecognised actions: log a warning and return None.
        For "go" with a location name: look it up in self._locations. Each
          entry is [x, y] or [x, y, yaw]. Return None if the name is missing.
        For "go" with raw coordinates: read x, y, and optional yaw directly.
        Return None for any malformed input.
        """
        if not isinstance(parsed, dict):
            return None
            
        action = parsed.get("action")
        if action == "stop":
            from action_msgs.srv import CancelGoal
            req = CancelGoal.Request()
            self._nav_client._cancel_client.call_async(req)
            self.get_logger().info('Stopped navigation (cancelled all goals).')
            return None
        elif action == "unknown":
            self.get_logger().warn(f"Unknown action reason: {parsed.get('reason')}")
            return None
        elif action == "go":
            if "location" in parsed:
                loc_name = parsed["location"]
                if loc_name in self._locations:
                    loc_data = self._locations[loc_name]
                    if len(loc_data) == 2:
                        return (float(loc_data[0]), float(loc_data[1]), None)
                    elif len(loc_data) >= 3:
                        return (float(loc_data[0]), float(loc_data[1]), float(loc_data[2]))
            
            # Fallback to x/y if location is missing, not found, or has no coordinates
            if "x" in parsed and "y" in parsed:
                try:
                    yaw_val = parsed.get("yaw")
                    return (float(parsed["x"]), float(parsed["y"]),
                            float(yaw_val) if yaw_val is not None else None)
                except ValueError:
                    pass
            
            if "location" in parsed:
                self.get_logger().warn(f"Location '{parsed['location']}' not found or has no coordinates.")
            return None
        return None

    # ── TODO 5 — Goal dispatch ────────────────────────────────────────────────

    def _send_goal(self, x: float, y: float, yaw_deg: float | None):
        """
        Dispatch (x, y, yaw_deg) to Nav2 in a background thread so the ROS
        executor is never blocked.
        """
        t = threading.Thread(target=self._send_goal_thread, args=(x, y, yaw_deg), daemon=True)
        t.start()

    def _send_goal_thread(self, x: float, y: float, yaw_deg: float | None):
        """
        Wait for the NavigateToPose action server (up to 60s), build a
        PoseStamped goal using self._frame_id and _yaw_to_quat(), and
        send it via self._nav_client.

        Store self._goal_xy, self._nav_start_time, and reset
        self._recovery_count before sending. Register
        self._goal_accepted_cb as the done callback and
        self._feedback_cb as the feedback callback.

        If the server never comes up, log an error, clear self._busy,
        and return.
        """
        if not self._nav_client.wait_for_server(timeout_sec=60.0):
            self.get_logger().error("Nav2 server not available.")
            with self._busy_lock:
                self._busy = False
            return

        if self._tf_buffer is not None:
            if not self._wait_for_transform(self._frame_id, self._base_frame, timeout_sec=5.0):
                self.get_logger().error(
                    f'Transform unavailable: {self._frame_id} -> {self._base_frame}. '
                    'Goal not sent until localization and transforms are ready.'
                )
                with self._busy_lock:
                    self._busy = False
                return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = self._frame_id
        # Use current sim-clock time — the executor has been processing /clock
        # messages well before the user types a command, so the clock is valid.
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        
        goal_msg.pose.pose.position.x = float(x)
        goal_msg.pose.pose.position.y = float(y)
        
        # When no explicit yaw was requested, use the robot's current heading
        # from the map→base_link TF.  The previous bee-line approach
        # (atan2 toward goal) forced SmacPlannerHybrid into orientations that
        # pointed straight into obstacles.  Current heading + relaxed
        # yaw_goal_tolerance lets the planner choose a feasible arrival pose.
        if yaw_deg is None:
            tf_pose = self._get_tf_pose()
            if tf_pose is not None:
                yaw_deg = math.degrees(tf_pose[2])
                # Update current_pose from the more accurate TF source
                self._current_pose = (tf_pose[0], tf_pose[1])
            else:
                yaw_deg = 0.0
        
        qz, qw = _yaw_to_quat(yaw_deg)
        goal_msg.pose.pose.orientation.z = qz
        goal_msg.pose.pose.orientation.w = qw
        
        self._goal_xy = (x, y)
        self._nav_start_time = time.time()
        self._recovery_count = 0
        
        self.get_logger().info(
            f'Sending Nav2 goal: ({x:.2f}, {y:.2f}) yaw={yaw_deg:.1f}° in frame={self._frame_id}')
        future = self._nav_client.send_goal_async(goal_msg, feedback_callback=self._feedback_cb)
        future.add_done_callback(self._goal_accepted_cb)

    # ── TODO 6 — Result handling ──────────────────────────────────────────────

    def _result_cb(self, future):
        """
        Called when Nav2 finishes (success or failure).

        Read future.result().status and compare against GoalStatus constants.
        Log whether the goal succeeded or failed, how long it took
        (self._nav_start_time), and how many recoveries Nav2 triggered
        (self._recovery_count).

        If successful and both self._goal_xy and self._current_pose are
        available, compute the Euclidean distance between them and log it
        as the accuracy of the navigation.

        Always clear self._busy at the end (acquire self._busy_lock).
        """
        status = future.result().status
        elapsed = time.time() - self._nav_start_time if self._nav_start_time else 0.0
        
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info(f"Goal succeeded in {elapsed:.2f}s with {self._recovery_count} recoveries.")
            if self._goal_xy and self._current_pose:
                dist = math.hypot(self._goal_xy[0] - self._current_pose[0], self._goal_xy[1] - self._current_pose[1])
                self.get_logger().info(f"Accuracy (Euclidean distance to goal): {dist:.3f}m")
        else:
            self.get_logger().warn(f"Goal failed with status {status}. Elapsed: {elapsed:.2f}s. Recoveries: {self._recovery_count}.")
            
        with self._busy_lock:
            self._busy = False

    # ── callbacks — do not modify ─────────────────────────────────────────────

    def _amcl_cb(self, msg: PoseWithCovarianceStamped):
        p = msg.pose.pose.position
        self._current_pose = (p.x, p.y)
        self._current_pose_source = '/amcl_pose'
        self.get_logger().info('Localization source ready: /amcl_pose')

    def _pose_cb(self, msg: PoseWithCovarianceStamped):
        p = msg.pose.pose.position
        self._current_pose = (p.x, p.y)
        if self._current_pose_source != '/pose':
            self._current_pose_source = '/pose'
            self.get_logger().info(f'Localization source ready: /pose (frame={msg.header.frame_id})')

    def _odom_cb(self, msg: Odometry):
        # Low priority — only use if no localized pose source is active.
        if self._current_pose_source not in ('/amcl_pose', '/pose'):
            p = msg.pose.pose.position
            self._current_pose = (p.x, p.y)
            if self._current_pose_source != '/odom':
                self._current_pose_source = '/odom'
                self.get_logger().info('Pose fallback active: /odom')

    def _wait_for_transform(self, source_frame: str, target_frame: str, timeout_sec: float = 5.0) -> bool:
        if self._tf_buffer is None:
            return True
        deadline = self.get_clock().now() + Duration(seconds=timeout_sec)
        while self.get_clock().now() < deadline:
            try:
                self._tf_buffer.lookup_transform(
                    source_frame,
                    target_frame,
                    rclpy.time.Time())
                return True
            except Exception:
                time.sleep(0.1)
        return False

    def _get_tf_pose(self):
        """Get (x, y, yaw_rad) from map→base_link TF. Returns None on failure."""
        if self._tf_buffer is None:
            return None
        try:
            t = self._tf_buffer.lookup_transform(
                self._frame_id, self._base_frame, rclpy.time.Time())
            x = t.transform.translation.x
            y = t.transform.translation.y
            q = t.transform.rotation
            yaw = math.atan2(
                2.0 * (q.w * q.z + q.x * q.y),
                1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            return (x, y, yaw)
        except Exception:
            return None

    def _feedback_cb(self, fb):
        dist = fb.feedback.distance_remaining
        self._recovery_count = fb.feedback.number_of_recoveries
        if dist > 0.0:
            self.get_logger().info(
                f'  distance remaining: {dist:.2f}m', throttle_duration_sec=3.0)

    def _goal_accepted_cb(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error('Goal rejected by Nav2.')
            with self._busy_lock:
                self._busy = False
            return
        handle.get_result_async().add_done_callback(self._result_cb)

    def _text_cmd_cb(self, msg: String):
        self._process(msg.data.strip())

    def handle_typed(self, text: str):
        with self._busy_lock:
            busy = self._busy
        if busy:
            print('Still navigating — wait or type "stop".', flush=True)
            return
        self._process(text)

    def _process(self, text: str):
        self.get_logger().info(f'Command: "{text}"')
        print(f'   Asking {self._ollama_model}…', flush=True)
        parsed = self._parse_command(text)
        if parsed is None:
            return
        self.get_logger().info(f'LLM parsed: {parsed}')
        goal = self._resolve_goal(parsed)
        if goal:
            if self._current_pose is None:
                self.get_logger().warn(
                    'No localization pose received yet; sending goal anyway. '
                    'Nav2 will still execute if transforms and map frame are available.'
                )
            with self._busy_lock:
                self._busy = True
            self._send_goal(*goal)


# ── main — do not modify ──────────────────────────────────────────────────────

def _ui_loop(node: LLMNavigator):
    print('\n─────────────────────────────────────────', flush=True)
    print(' LLM Navigator  |  ctrl-C to quit', flush=True)
    print(' Type a command → send as text', flush=True)
    print('─────────────────────────────────────────\n', flush=True)
    while rclpy.ok():
        try:
            line = input('> ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line:
            node.handle_typed(line)


def main(args=None):
    rclpy.init(args=args)
    node = LLMNavigator()

    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        _ui_loop(node)
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()