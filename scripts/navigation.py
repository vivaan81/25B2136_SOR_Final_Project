#!/usr/bin/env python3
"""
Custom obstacle-avoidance navigator (no Nav2 required).

All tuning values are ROS 2 parameters — override at launch:
  ros2 run diff_drive_robot navigation.py --ros-args \
      -p goal_x:=3.0 -p goal_y:=2.0 -p base_speed:=0.8
"""

import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from geometry_msgs.msg import Twist, PoseStamped, PoseWithCovarianceStamped
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
import math
import numpy as np

try:
    from tf2_ros import Buffer, TransformListener
    from tf2_geometry_msgs import do_transform_pose
except ImportError:  # pragma: no cover - optional dependency fallback
    Buffer = None
    TransformListener = None
    do_transform_pose = None


class ReliableObstacleNavigator(Node):
    def __init__(self):
        super().__init__('obstacle_avoidance_navigator')

        self.declare_parameter('goal_x',             5.0)
        self.declare_parameter('goal_y',             4.0)
        self.declare_parameter('goal_frame',         'map')
        self.declare_parameter('obstacle_threshold', 0.60) # Decreased from 1.0 to fit narrow gaps
        self.declare_parameter('clearance_required', 0.80) # Decreased from 2.0 to fit corridors
        self.declare_parameter('move_distance',      0.8)
        self.declare_parameter('scan_angle_deg',     45.0) # Narrowed from 60.0 to avoid clipping side walls
        self.declare_parameter('front_angle_deg',    20.0) # Narrowed from 30.0 for precise front sensing
        self.declare_parameter('base_speed',         0.4)
        self.declare_parameter('turn_speed',         0.6)
        self.declare_parameter('goal_tolerance',     0.1)
        self.declare_parameter('timer_period',       0.05)
        self.declare_parameter('cmd_vel_topic',      '/cmd_vel')
        self.declare_parameter('scan_topic',         '/scan')
        self.declare_parameter('odom_topic',         '/odom')
        self.declare_parameter('pose_topic',         '/amcl_pose')
        self.declare_parameter('fallback_pose_topic','/pose')

        self.goal = [
            self.get_parameter('goal_x').value,
            self.get_parameter('goal_y').value,
        ]
        self.goal_frame = self.get_parameter('goal_frame').value
        self.obstacle_threshold = self.get_parameter('obstacle_threshold').value
        self.clearance_required = self.get_parameter('clearance_required').value
        self.move_distance      = self.get_parameter('move_distance').value
        self.scan_angle         = math.radians(self.get_parameter('scan_angle_deg').value)
        self.front_angle_range  = math.radians(self.get_parameter('front_angle_deg').value)
        self.base_speed         = self.get_parameter('base_speed').value
        self.turn_speed         = self.get_parameter('turn_speed').value
        self.goal_tolerance     = self.get_parameter('goal_tolerance').value

        cmd_vel_topic = self.get_parameter('cmd_vel_topic').value
        scan_topic    = self.get_parameter('scan_topic').value
        odom_topic    = self.get_parameter('odom_topic').value
        pose_topic    = self.get_parameter('pose_topic').value
        fallback_pose_topic = self.get_parameter('fallback_pose_topic').value

        self.cmd_vel_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        self.scan_sub = self.create_subscription(
            LaserScan, scan_topic, self.scan_callback, 10)
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self.odom_callback, 10)
        self.pose_sub = self.create_subscription(
            PoseWithCovarianceStamped, pose_topic, self.pose_callback, 10)
        self.fallback_pose_sub = self.create_subscription(
            PoseWithCovarianceStamped, fallback_pose_topic, self.pose_callback, 10)

        if Buffer is not None and TransformListener is not None and do_transform_pose is not None:
            self.tf_buffer = Buffer(cache_time=Duration(seconds=30.0))
            self.tf_listener = TransformListener(self.tf_buffer, self)
        else:
            self.tf_buffer = None
            self.tf_listener = None

        self.state      = 'GOAL_SEEK'
        self.robot_pos  = [0.0, 0.0, 0.0]   # x, y, yaw
        self.robot_frame_id = 'odom'
        self.start_pos  = [0.0, 0.0]
        self.target_yaw = 0.0
        self.laser_ranges: list = []
        self.laser_angles: list = []
        self._odom_received = False   # guard: don't navigate until first pose arrives

        timer_period = self.get_parameter('timer_period').value
        self.create_timer(timer_period, self.navigate)

        self.get_logger().info(
            f'Navigator ready. Goal: ({self.goal[0]}, {self.goal[1]}) in frame={self.goal_frame}')

    # ------------------------------------------------------------------
    # Callbacks — do not modify
    # ------------------------------------------------------------------
    def _update_pose_from_quat(self, x: float, y: float, q, frame_id: str):
        self.robot_pos[0] = x
        self.robot_pos[1] = y
        self.robot_pos[2] = math.atan2(
            2 * (q.w * q.z + q.x * q.y),
            1 - 2 * (q.y ** 2 + q.z ** 2))
        self.robot_frame_id = frame_id
        if not self._odom_received:
            self._odom_received = True
            self.get_logger().info(
                f'First pose received at ({x:.3f}, {y:.3f}) in frame={frame_id}. Navigation active.')

    def _transform_to_goal_frame(self, pose_stamped: PoseStamped):
        if not self.tf_buffer or not self.goal_frame or self.goal_frame == pose_stamped.header.frame_id:
            return pose_stamped

        try:
            # Use rclpy.time.Time() ("latest available") instead of now() to avoid
            # sim-time vs wall-time mismatch when use_sim_time is not set.
            transform = self.tf_buffer.lookup_transform(
                self.goal_frame,
                pose_stamped.header.frame_id,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.05),
            )
            # do_transform_pose expects a bare Pose, not PoseStamped — unwrap first,
            # then re-wrap the result so the return type stays consistent.
            transformed_pose = do_transform_pose(pose_stamped.pose, transform)
            result = PoseStamped()
            result.header.frame_id = self.goal_frame
            result.pose = transformed_pose
            return result
        except Exception as exc:
            self.get_logger().debug(
                f'TF lookup failed ({pose_stamped.header.frame_id} → {self.goal_frame}): {exc}. '
                f'robot_pos will use raw odom frame — goal coordinates must also be in odom frame.')
            return pose_stamped

    def odom_callback(self, msg):
        self._update_pose_from_quat(
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.orientation,
            msg.header.frame_id,
        )
        if self.goal_frame and self.goal_frame != msg.header.frame_id and self.tf_buffer is not None:
            pose_stamped = PoseStamped()
            pose_stamped.header.frame_id = msg.header.frame_id
            pose_stamped.header.stamp = self.get_clock().now().to_msg()
            pose_stamped.pose.position.x = msg.pose.pose.position.x
            pose_stamped.pose.position.y = msg.pose.pose.position.y
            pose_stamped.pose.position.z = msg.pose.pose.position.z
            pose_stamped.pose.orientation = msg.pose.pose.orientation
            transformed = self._transform_to_goal_frame(pose_stamped)
            tx, ty = transformed.pose.position.x, transformed.pose.position.y
            raw_x, raw_y = msg.pose.pose.position.x, msg.pose.pose.position.y
            if math.hypot(tx - raw_x, ty - raw_y) < 3.0:
                # Sanity check passed: SLAM correction is reasonable, use map-frame position.
                self.robot_pos[0] = tx
                self.robot_pos[1] = ty
                self.robot_frame_id = self.goal_frame
            else:
                self.get_logger().warn(
                    f'TF gave position ({tx:.2f},{ty:.2f}) vs odom ({raw_x:.2f},{raw_y:.2f}) '
                    f'— correction > 3m, SLAM state looks corrupted. Using raw odom. '
                    f'Restart the simulation to reset SLAM.')

    def pose_callback(self, msg):
        self._update_pose_from_quat(
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.orientation,
            msg.header.frame_id,
        )
        if self.goal_frame and self.goal_frame != msg.header.frame_id and self.tf_buffer is not None:
            pose_stamped = PoseStamped()
            pose_stamped.header.frame_id = msg.header.frame_id
            pose_stamped.header.stamp = self.get_clock().now().to_msg()
            pose_stamped.pose.position.x = msg.pose.pose.position.x
            pose_stamped.pose.position.y = msg.pose.pose.position.y
            pose_stamped.pose.position.z = msg.pose.pose.position.z
            pose_stamped.pose.orientation = msg.pose.pose.orientation
            transformed = self._transform_to_goal_frame(pose_stamped)
            self.robot_pos[0] = transformed.pose.position.x
            self.robot_pos[1] = transformed.pose.position.y
            self.robot_frame_id = self.goal_frame

    def scan_callback(self, msg):
        self.laser_ranges = msg.ranges
        if len(self.laser_angles) != len(msg.ranges):
            self.laser_angles = [
                msg.angle_min + i * msg.angle_increment
                for i in range(len(msg.ranges))]

    def distance_moved(self):
        return math.hypot(
            self.robot_pos[0] - self.start_pos[0],
            self.robot_pos[1] - self.start_pos[1])

    # ------------------------------------------------------------------
    # TODO 1 — Front obstacle distance
    # ------------------------------------------------------------------
    def get_front_obstacle_distance(self):
        """
        Return the minimum lidar range within self.front_angle_range of
        straight ahead. Return float('inf') if no scan data is available.

        Use self.laser_ranges and self.laser_angles.
        """
        if not self.laser_ranges:
            return float('inf')
            
        min_dist = float('inf')
        for r, a in zip(self.laser_ranges, self.laser_angles):
            a_norm = (a + math.pi) % (2 * math.pi) - math.pi
            if abs(a_norm) <= self.front_angle_range:
                if not math.isnan(r) and r > 0.0:
                    min_dist = min(min_dist, r)
        return min_dist

    # ------------------------------------------------------------------
    # TODO 2 — Clear direction search
    # ------------------------------------------------------------------
    def find_clear_direction(self):
        """
        Scan candidate headings between -90° and +90° (relative to the robot).
        For each sector, compute the minimum range. Pick the heading whose
        minimum range exceeds self.clearance_required and is the largest.

        Return (True, absolute_yaw)  if a clear direction is found.
        Return (False, goal_yaw)     if nothing is clear (fall back to goal).

        Use self.laser_ranges, self.laser_angles, self.scan_angle,
        self.clearance_required, and self.robot_pos.
        """
        goal_yaw = math.atan2(self.goal[1] - self.robot_pos[1],
                              self.goal[0] - self.robot_pos[0])

        if not self.laser_ranges:
            return False, goal_yaw

        best_clearance = -1.0
        best_heading = 0.0
        best_diff_to_goal = float('inf')

        for h_deg in range(-90, 91, 5):
            h_rad = math.radians(h_deg)
            min_r = float('inf')

            for r, a in zip(self.laser_ranges, self.laser_angles):
                a_norm = (a + math.pi) % (2 * math.pi) - math.pi
                diff = (a_norm - h_rad + math.pi) % (2 * math.pi) - math.pi
                
                if abs(diff) <= self.scan_angle / 2.0:
                    if not math.isnan(r) and r > 0.0:
                        min_r = min(min_r, r)
            
            abs_yaw = (self.robot_pos[2] + h_rad + math.pi) % (2 * math.pi) - math.pi
            diff_to_goal = abs((abs_yaw - goal_yaw + math.pi) % (2 * math.pi) - math.pi)

            if min_r > best_clearance + 0.01:
                best_clearance = min_r
                best_heading = h_rad
                best_diff_to_goal = diff_to_goal
            elif abs(min_r - best_clearance) <= 0.01 or (math.isinf(min_r) and math.isinf(best_clearance)):
                if diff_to_goal < best_diff_to_goal:
                    best_clearance = min_r
                    best_heading = h_rad
                    best_diff_to_goal = diff_to_goal

        if best_clearance >= self.clearance_required:
            absolute_yaw = (self.robot_pos[2] + best_heading + math.pi) % (2 * math.pi) - math.pi
            return True, absolute_yaw
        else:
            return False, goal_yaw

    # ------------------------------------------------------------------
    # TODO 3 — Navigation FSM
    # ------------------------------------------------------------------
    def navigate(self):
        """
        Timer callback — runs every self.timer_period seconds.

        States: GOAL_SEEK → FIND_CLEAR → MOVE_CLEAR → REALIGN → GOAL_SEEK
        """
        # Don't act until at least one real pose has arrived from /odom or /amcl_pose.
        # Without this guard, robot_pos=[0,0,0] causes wrong heading on every relaunch.
        if not self._odom_received:
            return

        msg = Twist()
        
        dx = self.goal[0] - self.robot_pos[0]
        dy = self.goal[1] - self.robot_pos[1]
        dist_to_goal = math.hypot(dx, dy)
        goal_yaw = math.atan2(dy, dx)
        yaw = self.robot_pos[2]
        
        if self.state == 'GOAL_SEEK':
            if dist_to_goal <= self.goal_tolerance:
                self.cmd_vel_pub.publish(msg)
                return
            
            front_dist = self.get_front_obstacle_distance()
            # Only divert if the obstacle is actually between us and the goal.
            # If the obstacle is farther than the goal, it's the wall *beyond*
            # the goal — don't divert, just keep driving and let goal_tolerance fire.
            if front_dist < self.obstacle_threshold and front_dist < dist_to_goal:
                self.state = 'FIND_CLEAR'
            else:
                yaw_diff = (goal_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
                if abs(yaw_diff) > math.radians(20.0):
                    # Heading too far off — spin in place first.
                    # Driving while >20° misaligned creates a wide arc that bleeds
                    # lateral position error (e.g. the x-drift seen on a 90° turn).
                    msg.angular.z = math.copysign(
                        min(abs(yaw_diff) * 2.0, self.turn_speed), yaw_diff)
                    msg.linear.x = 0.0
                else:
                    # Aligned within 20° — drive forward with proximity tapering.
                    proximity_scale = min(1.0, dist_to_goal / 0.5)
                    msg.angular.z = yaw_diff * 2.0 * max(0.3, proximity_scale)
                    msg.linear.x = self.base_speed * proximity_scale * max(0.0, math.cos(yaw_diff))
                

        elif self.state == 'FIND_CLEAR':
            found, target = self.find_clear_direction()
            self.target_yaw = target
            
            yaw_diff = (self.target_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
            if abs(yaw_diff) < math.radians(5.0):
                self.state = 'MOVE_CLEAR'
                self.start_pos = [self.robot_pos[0], self.robot_pos[1]]
            else:
                msg.angular.z = yaw_diff * 2.0

        elif self.state == 'MOVE_CLEAR':
            if self.get_front_obstacle_distance() < self.obstacle_threshold:
                self.state = 'FIND_CLEAR'
            elif self.distance_moved() >= self.move_distance:
                self.state = 'REALIGN'
            else:
                yaw_diff = (self.target_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
                msg.angular.z = yaw_diff * 2.0
                msg.linear.x = self.base_speed
                
        elif self.state == 'REALIGN':
            yaw_diff = (goal_yaw - yaw + math.pi) % (2 * math.pi) - math.pi
            if abs(yaw_diff) < math.radians(5.0):
                self.state = 'GOAL_SEEK'
            else:
                msg.angular.z = yaw_diff * 2.0

        if math.isnan(msg.linear.x): msg.linear.x = 0.0
        if math.isnan(msg.angular.z): msg.angular.z = 0.0
        
        msg.linear.x = max(-self.base_speed, min(self.base_speed, msg.linear.x))
        msg.angular.z = max(-self.turn_speed, min(self.turn_speed, msg.angular.z))
        
        self.cmd_vel_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = ReliableObstacleNavigator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()