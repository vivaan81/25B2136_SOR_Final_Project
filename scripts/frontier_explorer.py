#!/usr/bin/env python3
"""
Frontier-based autonomous exploration.

All tuning values are ROS 2 parameters — override at launch:
  ros2 run diff_drive_robot frontier_explorer.py --ros-args \
      -p min_frontier_size:=15 -p revisit_radius:=1.0

Run alongside slam.launch.py (mapping mode):
  ros2 launch diff_drive_robot slam.launch.py
  ros2 run diff_drive_robot frontier_explorer.py
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
import tf2_ros

from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import PoseStamped, Twist
from action_msgs.msg import GoalStatus

import numpy as np
import math
from collections import deque
import subprocess
import os


class FrontierExplorer(Node):
    def __init__(self):
        super().__init__('frontier_explorer')

        self.declare_parameter('min_frontier_size', 10) # Raised from 5 to avoid noise
        self.declare_parameter('revisit_radius',    1.0) # Raised from 0.3m to 1.0m to prevent stuck loops
        self.declare_parameter('poll_period',       1.5)
        self.declare_parameter('map_topic',         '/map')
        self.declare_parameter('action_name',       'navigate_to_pose')
        self.declare_parameter('goal_frame',        'map')
        self.declare_parameter('base_frame',        'base_link')
        self.declare_parameter('min_goal_distance', 0.50) # Raised from 0.35m to avoid oscillating close to goals
        self.declare_parameter('map_save_path',     '')

        self._min_size      = self.get_parameter('min_frontier_size').value
        self._revisit_r     = self.get_parameter('revisit_radius').value
        self._goal_frame    = self.get_parameter('goal_frame').value
        self._base_frame    = self.get_parameter('base_frame').value
        self._min_goal_dist = self.get_parameter('min_goal_distance').value
        self._map_save_path = self.get_parameter('map_save_path').value.strip()
        map_topic           = self.get_parameter('map_topic').value
        action_name         = self.get_parameter('action_name').value
        poll_period         = self.get_parameter('poll_period').value

        self._tf_buffer   = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self._map: OccupancyGrid | None = None
        self._navigating = False
        self._need_map_update = False
        self._visited: list[tuple[float, float]] = []
        self._iteration = 0
        self._map_saved = False

        self._nav_client = ActionClient(self, NavigateToPose, action_name)
        self._cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self._map_sub = self.create_subscription(
            OccupancyGrid, map_topic, self._map_callback, 1)

        self.get_logger().info('Waiting for Nav2 action server...')
        self._nav_client.wait_for_server()
        self.get_logger().info('Ready. Waiting for map...')

        self.create_timer(poll_period, self._explore)

    # ------------------------------------------------------------------
    # Callbacks — do not modify
    # ------------------------------------------------------------------
    def _map_callback(self, msg: OccupancyGrid):
        self._map = msg
        self._need_map_update = False

    def _already_visited(self, fx, fy):
        return any(
            math.hypot(fx - vx, fy - vy) < self._revisit_r
            for vx, vy in self._visited)

    def _robot_position(self):
        try:
            tf = self._tf_buffer.lookup_transform(
                self._goal_frame, self._base_frame, rclpy.time.Time())
            return (
                tf.transform.translation.x,
                tf.transform.translation.y,
            )
        except Exception:
            self.get_logger().debug(
                f'Waiting for TF {self._goal_frame} -> {self._base_frame}')
            return None

    def _send_goal(self, x: float, y: float):
        self._navigating = True
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = self._goal_frame
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(x)
        goal_msg.pose.pose.position.y = float(y)
        goal_msg.pose.pose.orientation.w = 1.0
        future = self._nav_client.send_goal_async(goal_msg)
        future.add_done_callback(self._goal_response_cb)

    def _goal_response_cb(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().warn('Goal rejected. Trying next frontier.')
            self._navigating = False
            return
        handle.get_result_async().add_done_callback(self._result_cb)

    def _result_cb(self, future):
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info('Frontier reached. Searching for next...')
        else:
            self.get_logger().warn(f'Navigation failed (status={status}).')
        self._navigating = False
        self._need_map_update = True

    def _save_map_once(self):
        if self._map_saved or not self._map_save_path:
            return
        save_prefix = os.path.expanduser(self._map_save_path)
        save_dir = os.path.dirname(save_prefix)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        self.get_logger().info(f'Auto-saving map to: {save_prefix}')
        try:
            subprocess.run(
                ['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', save_prefix],
                check=True)
            self._map_saved = True
            self.get_logger().info('Map saved successfully.')
        except Exception as exc:
            self.get_logger().error(f'Failed to save map: {exc}')

    def _finish_exploration(self):
        if self._map_save_path:
            self.get_logger().info(f'Final map save to {self._map_save_path} ...')
            try:
                subprocess.run(
                    ['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', self._map_save_path],
                    check=True)
                self.get_logger().info('Map saved successfully.')
            except subprocess.CalledProcessError as e:
                self.get_logger().error(f'Failed to save map: {e}')
        self.get_logger().info('Shutting down explorer.')
        raise SystemExit(0)

    # ------------------------------------------------------------------
    # Main exploration loop — do not modify
    # ------------------------------------------------------------------
    def _explore(self):
        if self._map is None or self._navigating or self._need_map_update:
            return

        frontiers = self._find_frontiers()
        if not frontiers:
            self.get_logger().info('No frontiers — exploration complete.')
            self._save_map_once()
            return

        goal = self._best_frontier(frontiers)
        if goal is None:
            self.get_logger().info('All frontiers already visited. Exploration complete!')
            self._finish_exploration()
            return

        self._iteration += 1
        if self._map_save_path and self._iteration % 10 == 0:
            subprocess.Popen(
                ['ros2', 'run', 'nav2_map_server', 'map_saver_cli', '-f', self._map_save_path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        self.get_logger().info(
            f'Navigating to frontier ({goal[0]:.2f}, {goal[1]:.2f})')
        self._visited.append(goal)
        self._send_goal(*goal)

    # ------------------------------------------------------------------
    # TODO 1 — Frontier detection
    # ------------------------------------------------------------------
    def _find_frontiers(self) -> list[tuple[float, float]]:
        """
        Read self._map (an OccupancyGrid) and return a list of (x, y)
        world-coordinate centroids, one per frontier cluster.
        """
        grid = np.array(self._map.data, dtype=np.int8).reshape(self._map.info.height, self._map.info.width)
        
        # Free cells are 0, unknown are -1.
        free_mask = (grid == 0)
        unknown_mask = (grid == -1)
        
        # Roll masks to find adjacent cells (4-connected)
        unknown_up = np.roll(unknown_mask, 1, axis=0)
        unknown_up[0, :] = False
        unknown_down = np.roll(unknown_mask, -1, axis=0)
        unknown_down[-1, :] = False
        unknown_left = np.roll(unknown_mask, 1, axis=1)
        unknown_left[:, 0] = False
        unknown_right = np.roll(unknown_mask, -1, axis=1)
        unknown_right[:, -1] = False
        
        adjacent_to_unknown = unknown_up | unknown_down | unknown_left | unknown_right
        frontier_mask = free_mask & adjacent_to_unknown
        
        frontier_cells = np.argwhere(frontier_mask)
        if len(frontier_cells) == 0:
            return []
            
        # BFS clustering
        visited = set()
        clusters = []
        frontier_set = set(map(tuple, frontier_cells))
        
        for cell in frontier_cells:
            cell_tup = tuple(cell)
            if cell_tup in visited:
                continue
                
            cluster = []
            queue = deque([cell_tup])
            visited.add(cell_tup)
            
            while queue:
                curr = queue.popleft()
                cluster.append(curr)
                y, x = curr
                
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    n_tup = (y + dy, x + dx)
                    if n_tup in frontier_set and n_tup not in visited:
                        visited.add(n_tup)
                        queue.append(n_tup)
                        
            if len(cluster) >= self._min_size:
                clusters.append(cluster)
                
        res = self._map.info.resolution
        origin_x = self._map.info.origin.position.x
        origin_y = self._map.info.origin.position.y
        
        centroids = []
        for cluster in clusters:
            # Filter out cells that are too close to previously visited goals
            valid_cells = []
            for cy, cx in cluster:
                wx = origin_x + (cx + 0.5) * res
                wy = origin_y + (cy + 0.5) * res
                if not self._already_visited(wx, wy):
                    valid_cells.append((cy, cx))
                    
            if not valid_cells:
                continue
                
            # Compute pure centroid of the remaining valid cells
            avg_y = sum(c[0] for c in valid_cells) / len(valid_cells)
            avg_x = sum(c[1] for c in valid_cells) / len(valid_cells)
            
            # OPTIMIZATION: Instead of using the raw mathematical average (which can fall inside a wall
            # if the frontier is curved), select the actual free grid cell closest to the average.
            best_cell = min(valid_cells, key=lambda c: math.hypot(c[1] - avg_x, c[0] - avg_y))
            cy, cx = best_cell
            
            world_x = origin_x + (cx + 0.5) * res
            world_y = origin_y + (cy + 0.5) * res
            centroids.append((world_x, world_y))
            
        if not centroids:
            if len(clusters) == 0:
                # No clusters found. Map is fully explored!
                return [(float('inf'), float('inf'))]
            else:
                # Clusters exist, but ALL their cells were filtered out as 'visited'!
                # This means the robot tried every part of the frontier and failed.
                # It is physically stuck! We must jiggle and retry.
                self.get_logger().warn("Robot is stuck (all frontiers visited but uncleared). Jiggling to recover!")
                twist = Twist()
                twist.linear.x = -0.2
                twist.angular.z = 0.5
                self._cmd_vel_pub.publish(twist)
                
                self._visited.clear()
                
                # Recalculate without the visited filter so we can return valid targets
                for cluster in clusters:
                    avg_y = sum(c[0] for c in cluster) / len(cluster)
                    avg_x = sum(c[1] for c in cluster) / len(cluster)
                    best_cell = min(cluster, key=lambda c: math.hypot(c[1] - avg_x, c[0] - avg_y))
                    cy, cx = best_cell
                    world_x = origin_x + (cx + 0.5) * res
                    world_y = origin_y + (cy + 0.5) * res
                    centroids.append((world_x, world_y))
            
        return centroids

    # ------------------------------------------------------------------
    # TODO 2 — Frontier selection
    # ------------------------------------------------------------------
    def _best_frontier(self, frontiers):
        """
        Given a list of (x, y) frontier centroids, return the one closest
        to the robot that has not already been visited and is at least
        self._min_goal_dist away.
        """
        if len(frontiers) == 1 and frontiers[0] == (float('inf'), float('inf')):
            return None
            
        robot_pos = self._robot_position()
        
        best_frontier = None
        min_dist = float('inf')
        
        # Fallback to prevent premature exit if all unvisited frontiers are < _min_goal_dist
        fallback_frontier = None
        fallback_dist = float('inf')
        
        for fx, fy in frontiers:
            if self._already_visited(fx, fy):
                continue
                
            if robot_pos is None:
                # TF lookup failed. Return the first valid frontier to keep the node alive.
                return (fx, fy)
                
            rx, ry = robot_pos
            dist = math.hypot(fx - rx, fy - ry)
            
            if dist < fallback_dist:
                fallback_dist = dist
                fallback_frontier = (fx, fy)
                
            if dist >= self._min_goal_dist:
                if dist < min_dist:
                    min_dist = dist
                    best_frontier = (fx, fy)
                    
        if best_frontier is not None:
            return best_frontier
        return fallback_frontier


def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()