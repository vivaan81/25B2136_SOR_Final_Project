# Robot Navigation & Autonomous Exploration System Report

This report presents a detailed analysis of the algorithms, parameters, and architectural decisions implemented for the differential-drive robot mapping and navigation task.

---

## 1. Teleoperation & Base Control

### Keystroke to Twist Mapping
The [keyboard_teleop.py](file:///home/ubuntu/Downloads/LLM-Controlled-Bot/scripts/keyboard_teleop.py) node maps terminal keystrokes directly to `geometry_msgs/msg/Twist` messages:
* The stdin reading thread is set to **raw mode** using `tty.setraw()`, allowing individual characters to be processed instantly without waiting for the `Enter` key.
* Multi-byte ANSI escape sequences (like `\x1b[A` for the Up Arrow) are caught using a double `select.select()` query. A primary read catches the `\x1b` escape prefix, and a secondary sub-millisecond read pulls the remaining directional bytes (`[A`, `[B`, etc.).
* Command variables (`self._lin_x` and `self._ang_z`) are synchronized under a `threading.Lock()` to prevent race conditions between the main keyboard-reading loop thread and the ROS timer publishing thread.

### The "Clean Stop" Requirement
Stop-on-release semantics are critical for software safety in autonomous and teleoperated robots:
* **The Safety Risk:** If a teleoperation script does not enforce stop-on-release, releasing a key leaves the last published non-zero velocity latching in the simulator. The robot will keep moving indefinitely at that speed.
* **Simulation Behavior:** In Gazebo, if the teleoperation node stops publishing or fails to send a zero-velocity message when a key is released, the physical simulation keeps applying the last command. The robot will crash into the nearest obstacle, slide, and thrash its wheels, causing slippage and corrupting the SLAM state estimation.
* **Implementation:** The node uses a non-blocking `select.select()` with a `0.1s` timeout. If no key is pressed within this window, `self._stop()` is triggered, immediately dropping linear and angular velocity commands to `0.0`.

---

## 2. Custom Navigation (FSM Analysis)

### Finite State Machine (FSM) Design
The [navigation.py](file:///home/ubuntu/Downloads/LLM-Controlled-Bot/scripts/navigation.py) script controls the robot via a 4-state Finite State Machine:

```mermaid
stateDiagram-v2
    [*] --> GOAL_SEEK
    GOAL_SEEK --> FIND_CLEAR : Obstacle detected within threshold
    FIND_CLEAR --> MOVE_CLEAR : Clear direction found & aligned
    MOVE_CLEAR --> FIND_CLEAR : New obstacle detected during movement
    MOVE_CLEAR --> REALIGN : Traveled 'move_distance' safely
    REALIGN --> GOAL_SEEK : Re-aligned to target yaw
```

The mathematical and sensor conditions triggering transitions are:
1. **`GOAL_SEEK` $\rightarrow$ `FIND_CLEAR`:** Triggered when `front_distance < obstacle_threshold` and `front_distance < dist_to_goal`. 
2. **`FIND_CLEAR` $\rightarrow$ `MOVE_CLEAR`:** Triggered when the absolute difference between `self.target_yaw` (found via sector search) and `yaw` is less than `5.0°` (`0.087 rad`).
3. **`MOVE_CLEAR` $\rightarrow$ `FIND_CLEAR`:** Triggered if a new front obstacle is detected closer than `obstacle_threshold` while the robot is driving clear.
4. **`MOVE_CLEAR` $\rightarrow$ `REALIGN`:** Triggered when the distance traveled from the start of the state exceeds `move_distance` (computed using Euclidean distance: $\Delta d = \sqrt{(x - x_s)^2 + (y - y_s)^2}$).
5. **`REALIGN` $\rightarrow$ `GOAL_SEEK`:** Triggered when the angular difference between the robot's heading and the goal heading is less than `5.0°`.

### Parameter Tuning
* **Front Obstacle Detection Angle (`front_angle_deg`):** 
  * *Decreasing it (e.g. 30° $\rightarrow$ 20°):* The robot becomes more narrow-sighted. It can drive through tight door openings easily, but it runs the risk of side-clipping obstacles or corner walls that fall outside this narrow field of view.
  * *Increasing it (e.g. 30° $\rightarrow$ 60°):* The robot becomes overly cautious. It will trigger avoidance maneuvers prematurely because of side obstacles, even if the path straight ahead is completely clear.
* **Clearance Threshold (`clearance_required`):** 
  * *Low clearance (e.g. 0.8m):* The robot will actively plan paths through narrow corridors and doorway gaps.
  * *High clearance (e.g. 2.0m):* The robot behaves as if it is much larger than its actual footprint. In a room divided by walls, it will get stuck in a spin-avoidance loop because no heading sector provides a full 2.0m clearance.

### FSM vs. PID Loops for Obstacle Avoidance
* **FSM Approach (navigation.py):**
  * *Pros:* Clear logical partitioning, easy to debug, deterministic sequence of maneuvers (turn $\rightarrow$ drive straight $\rightarrow$ realign).
  * *Cons:* Discontinuous motions; the robot must stop and spin in place to transition between states, making movement look rigid and slow.
* **PID Approach (pid_controller.py):**
  * *Pros:* Smooth, continuous control signals. The robot dynamically steers around obstacles while maintaining forward velocity, resulting in more fluid navigation.
  * *Cons:* Tuning multiple gains (heading, distance, wall-following) is highly complex, and it is prone to local minima (e.g., getting trapped oscillating in front of flat walls).

---

## 3. Frontier Exploration & Mapping

### Frontier Detection and BFS Clustering
The [frontier_explorer.py](file:///home/ubuntu/Downloads/LLM-Controlled-Bot/scripts/frontier_explorer.py) script detects and clusters frontier points from the `nav_msgs/msg/OccupancyGrid` map data:
1. **Reshaping Grid:** The 1D `data` array is reshaped to a 2D NumPy array of size $(H, W)$.
2. **Masking:**
   * A `free_mask` selects cells equal to `0` (explored free space).
   * An `unknown_mask` selects cells equal to `-1` (unexplored space).
3. **Adjacency Check:** A boundary check is conducted by rolling the `unknown_mask` in 4 directions (Up, Down, Left, Right) and intersecting it with the `free_mask`. Cells matching this intersection are tagged as frontier cells.
4. **BFS Clustering:** An unvisited frontier queue is maintained. For each cell, a standard breadth-first search (BFS) groups adjacent frontier cells into a single cluster list.
5. **Centroid Alignment:** For each valid cluster exceeding `min_frontier_size`, the cell closest to the mathematical average coordinate is chosen. This aligns the target exactly onto a free grid cell rather than placing it in occupied/unknown space.

### Parameter Tuning
* **Minimum Frontier Cluster Size (`min_frontier_size`):**
  * *Too Small (e.g. < 5):* The explorer will chase sensor noise, planning paths to tiny single-pixel artifacts on the map edges, leading to jittery, inefficient exploration.
  * *Too Large (e.g. > 20):* The explorer will ignore small unexplored pockets, leaving gaps in the final map.
* **Frontier Selection Logic (Nearest vs. Largest):**
  * *Nearest Frontier (Implemented):* Ensures high local efficiency. The robot cleans up the immediate area around it before moving to far-away zones, minimizing travel distance.
  * *Largest Frontier (Alternative):* The robot prioritizes large open unexplored rooms. This results in a "jumping" behavior where the robot travels back and forth across the map, creating a rough overview of the entire maze quickly but wasting travel time.

### Exploration Failure Analysis (Stuck Loop)
Our frontier explorer successfully maps rooms but gets stuck after finishing the left half of the divider. 
* **The Reason for the Failure:** The divider wall in `maze.world` creates a major spatial split. The only way to the right side is through the gap at the bottom. 
* Because all left-side frontiers are cleared, the closest remaining frontiers are on the right side of the wall. 
* Since the straight-line distance to those frontiers is short, but the path distance (around the wall) is very long, the local planner struggles. 
* Under standard Nav2 param limits, the robot fails to plan around the major divider wall, tags the destination as "visited/unreachable", and shuts down prematurely.

---

## 4. Dynamic Obstacle Tracking

### Closing-Ray Detection
The [obstacle_tracker.py](file:///home/ubuntu/Downloads/LLM-Controlled-Bot/scripts/obstacle_tracker.py) node identifies moving objects by analyzing rate of change in LiDAR ranges over time:
$$\text{closing\_speed} = \frac{R_{\text{prev}} - R_{\text{now}}}{\Delta t}$$
Where $R_{\text{prev}}$ is the range of the ray in a scan $N$ frames ago, and $R_{\text{now}}$ is the current range. If the closing speed is positive and exceeds `min_speed`, it indicates a physical object is moving toward the robot along that ray line.

### Parameter Tuning: `_lookback` and `_min_speed`
* **Lookback frames (`_lookback`):**
  * *Low Lookback (e.g. 1 frame):* High frequency noise in the laser scanner can easily trigger false speed readings. The derivative $\Delta R / \Delta t$ is extremely noisy because $\Delta t$ is tiny.
  * *High Lookback (e.g. 20 frames):* The speed measurement becomes smooth and robust to noise, but it introduces a significant latency. Fast-moving obstacles might already collide with the robot before N frames pass and the tracker registers the speed.
* **Minimum Speed (`_min_speed`):**
  * *Too Low (e.g. 0.02 m/s):* Static walls will be misclassified as moving obstacles if the robot's own odometry drifts slightly.
  * *Too High (e.g. 0.3 m/s):* Slow-moving objects (like a walking person or slowly moving barrel) will be ignored by the tracker.

### Single-Linkage Clustering
Points that pass the velocity filter are grouped into clusters using a distance threshold `_cluster_r` (0.4m):
* If a new coordinate is within `_cluster_r` of any point in an existing cluster, it is merged.
* **Impact of `_cluster_r`:**
  * *Too Small (e.g. 0.1m):* A single moving barrel will produce multiple separate clusters, causing RViz to draw multiple markers and spamming the output topic.
  * *Too Large (e.g. 1.0m):* Multiple separate moving obstacles will be merged into a single huge cluster, misrepresenting their actual size and centroid location.

---

## 5. LLM Integration & Prompt Engineering

### System Prompt (`_SYSTEM`)
The final system prompt used in [llm_nav.py](file:///home/ubuntu/Downloads/LLM-Controlled-Bot/scripts/llm_nav.py) is:

```text
You are a robot navigation assistant. Your task is to convert the user's natural language command into a JSON object.
Return ONLY a valid JSON object with no extra text, comments, or markdown.

Known locations: {locations}

You can handle these actions:
1. Go to raw coordinates. Use action "go" and provide "x" and "y". Only include "yaw" (degrees) if the user explicitly specifies a heading or orientation.
2. Go to a named location. Use action "go" and provide "location".
3. Stop. Use action "stop".
4. Anything else. Use action "unknown" and provide a "reason".

Examples:
User: "x 2.5 y 1.2"
{"action":"go","x":2.5,"y":1.2}

User: "go to x 1.0 y 2.0 facing north"
{"action":"go","x":1.0,"y":2.0,"yaw":90.0}

User: "go to hallway"
{"action":"go","location":"hallway"}

User: "stop"
{"action":"stop"}

User: "Sing a song for me"
{"action":"unknown","reason":"I can only handle navigation commands."}

User: "{command}"
```

### Prompt Engineering Process
* **Early Failures:** Initial prompts asked the model to parse commands but did not enforce JSON strictly. The LLM would output conversational text like *"Sure, navigating to room_a. Here is the JSON: {"action": "go", "location": "room_a"}"*. This crashed the string decoder.
* **Second Phase:** Adding JSON formatting arguments led to the model wrapping the output in markdown block fences (e.g., ` ```json ... ``` `).
* **The Solution:** The final prompt includes specific zero-shot and few-shot formatting instructions combined with Ollama's `"format": "json"` parameter constraint, guaranteeing that only the pure JSON structure is returned.

### Regex Extraction & Hallucination Handling
* **Regex Extraction:** To remain robust, the code utilizes `re.search(r'\{.*\}', text, re.DOTALL)` to extract the first `{...}` substring block before decoding, safely slicing away any accidental preamble or suffix text.
* **Hallucination Handling:** If the LLM generates a JSON command pointing to a location not in `locations.yaml` (e.g., `{"action": "go", "location": "secret_room"}`), the goal resolution logic in `llm_nav.py` catches this before launching an action. It logs a warning, skips sending the goal to Nav2, and responds with a status message informing the user that the location is unregistered.

---

## 6. Requested Visualizations

To complete this report and embed supporting visuals, please provide:
1. A screenshot of **Gazebo Sim** running the maze world with the robot.
2. A screenshot of **RViz** showing the live occupancy grid map being generated during exploration.
3. A screenshot of the **terminal** console output showing the `frontier_explorer.py` logging coordinates and goal updates.
