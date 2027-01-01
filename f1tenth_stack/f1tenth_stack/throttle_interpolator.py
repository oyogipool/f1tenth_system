# MIT License

# Copyright (c) 2020 Hongrui Zheng

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import rclpy
from time import monotonic_ns, thread_time_ns
from rclpy.node import Node

from std_msgs.msg import Float64

class ServoTimingStats:
    """Constant-space wall-time diagnostics; all durations are nanoseconds.

    Called by the single-threaded executor. Logging/aggregation are excluded
    from callback duration, but their delays appear in the next start interval.
    Threshold counts overlap: a 25 ms gap increments all three counters.
    """
    def __init__(self, now_ns, period_ns=5_000_000_000):
        self.window_start = now_ns
        self.period_ns = period_ns
        self.last_start = None
        self._reset()

    def _reset(self):
        self.count = self.intervals = 0
        self.interval_sum = self.interval_max = 0
        self.callback_sum = self.callback_max = 0
        self.publish_sum = self.publish_max = 0
        self.callback_cpu_sum = self.callback_cpu_max = 0
        self.publish_cpu_sum = self.publish_cpu_max = 0
        self.inputs = {'servo': [0, 0, 0, 0, 0], 'throttle': [0, 0, 0, 0, 0]}
        self.over4 = self.over10 = self.over20 = 0

    def record_input(self, kind, wall_ns, cpu_ns):
        # Count, wall sum/max, CPU sum/max. No per-message formatting or logging.
        values = self.inputs[kind]
        values[0] += 1
        values[1] += wall_ns
        values[2] = max(values[2], wall_ns)
        values[3] += cpu_ns
        values[4] = max(values[4], cpu_ns)

    def record(self, start, duration, publish_duration, cpu_duration=0, publish_cpu=0):
        if self.last_start is not None:
            gap = start - self.last_start
            self.intervals += 1
            self.interval_sum += gap
            self.interval_max = max(self.interval_max, gap)
            self.over4 += gap > 4_000_000
            self.over10 += gap > 10_000_000
            self.over20 += gap > 20_000_000
        self.last_start = start
        self.count += 1
        self.callback_sum += duration
        self.callback_max = max(self.callback_max, duration)
        self.publish_sum += publish_duration
        self.publish_max = max(self.publish_max, publish_duration)
        self.callback_cpu_sum += cpu_duration
        self.callback_cpu_max = max(self.callback_cpu_max, cpu_duration)
        self.publish_cpu_sum += publish_cpu
        self.publish_cpu_max = max(self.publish_cpu_max, publish_cpu)
        if start - self.window_start < self.period_ns:
            return None
        report = (
            f'servo timing: callbacks={self.count} intervals={self.intervals} '
            f'interval_ms(mean/max)={self.interval_sum / max(self.intervals, 1) / 1e6:.3f}/{self.interval_max / 1e6:.3f} '
            f'callback_ms(mean/max)={self.callback_sum / self.count / 1e6:.3f}/{self.callback_max / 1e6:.3f} '
            f'publish_ms(mean/max)={self.publish_sum / self.count / 1e6:.3f}/{self.publish_max / 1e6:.3f} '
            f'callback_cpu_ms(mean/max)={self.callback_cpu_sum / self.count / 1e6:.3f}/{self.callback_cpu_max / 1e6:.3f} '
            f'publish_cpu_ms(mean/max)={self.publish_cpu_sum / self.count / 1e6:.3f}/{self.publish_cpu_max / 1e6:.3f} '
            f'gaps_gt_4/10/20ms={self.over4}/{self.over10}/{self.over20}'
        )
        for kind, (count, wall_sum, wall_max, cpu_sum, cpu_max) in self.inputs.items():
            report += (f' | {kind}_input: n={count} '
                       f'wall_ms(mean/max)={wall_sum / max(count, 1) / 1e6:.3f}/{wall_max / 1e6:.3f} '
                       f'cpu_ms(mean/max)={cpu_sum / max(count, 1) / 1e6:.3f}/{cpu_max / 1e6:.3f}')
        self.window_start = start
        self._reset()
        return report

class ThrottleInterpolator(Node):
    def __init__(self):
        super().__init__('throttle_interpolator')

        self.declare_parameter('rpm_input_topic', 'commands/motor/unsmoothed_speed')
        self.declare_parameter('rpm_output_topic', 'commands/motor/speed')
        self.declare_parameter('servo_input_topic', 'commands/servo/unsmoothed_position')
        self.declare_parameter('servo_output_topic', 'commands/servo/position')
        self.declare_parameter('max_acceleration')
        self.declare_parameter('speed_max')
        self.declare_parameter('speed_min')
        self.declare_parameter('throttle_smoother_rate')
        self.declare_parameter('speed_to_erpm_gain')
        self.declare_parameter('max_servo_speed')
        self.declare_parameter('steering_angle_to_servo_gain')
        self.declare_parameter('servo_smoother_rate')
        self.declare_parameter('servo_max')
        self.declare_parameter('servo_min')
        self.declare_parameter('steering_angle_to_servo_offset')
        self.declare_parameter('servo_timing_diagnostics', True)

        self.rpm_input_topic = self.get_parameter('rpm_input_topic').value
        self.rpm_output_topic = self.get_parameter('rpm_output_topic').value
        self.servo_input_topic = self.get_parameter('servo_input_topic').value
        self.servo_output_topic = self.get_parameter('servo_output_topic').value
        self.max_acceleration = self.get_parameter('max_acceleration').value
        self.max_rpm = self.get_parameter('speed_max').value
        self.min_rpm = self.get_parameter('speed_min').value
        self.throttle_smoother_rate = self.get_parameter('throttle_smoother_rate').value
        self.speed_to_erpm_gain = self.get_parameter('speed_to_erpm_gain').value
        self.max_servo_speed = self.get_parameter('max_servo_speed').value
        self.steering_angle_to_servo_gain = self.get_parameter('steering_angle_to_servo_gain').value
        self.servo_smoother_rate = self.get_parameter('servo_smoother_rate').value
        self.max_servo = self.get_parameter('servo_max').value
        self.min_servo = self.get_parameter('servo_min').value
        self.last_servo = self.get_parameter('steering_angle_to_servo_offset').value

        self.last_rpm = 0
        self.desired_rpm = self.last_rpm
        self.desired_servo_position = self.last_servo

        self.rpm_output = self.create_publisher(Float64, self.rpm_output_topic, 1)
        self.servo_output = self.create_publisher(Float64, self.servo_output_topic, 1)

        self.rpm_sub = self.create_subscription(
            Float64,
            self.rpm_input_topic,
            self._process_throttle_command,
            1)
        self.servo_sub = self.create_subscription(
            Float64,
            self.servo_input_topic,
            self._process_servo_command,
            1)

        self.last_servo_publish_ns = self.get_clock().now().nanoseconds
        self.servo_timing = (ServoTimingStats(monotonic_ns())
                             if self.get_parameter('servo_timing_diagnostics').value else None)
        self.servo_timer = self.create_timer(1.0/self.servo_smoother_rate, self._publish_servo_command)

        self.max_delta_rpm = abs(self.speed_to_erpm_gain * self.max_acceleration / self.throttle_smoother_rate)
        self.rmp_timer = self.create_timer(1.0/self.throttle_smoother_rate, self._publish_throttle_command)

    def _publish_throttle_command(self):
        desired_delta = self.desired_rpm-self.last_rpm
        clipped_delta = max(min(desired_delta, self.max_delta_rpm), -self.max_delta_rpm)
        smoothed_rpm = self.last_rpm + clipped_delta
        self.last_rpm = smoothed_rpm
        rpm_msg = Float64()
        rpm_msg.data = float(smoothed_rpm)
        self.rpm_output.publish(rpm_msg)
            
    def _process_throttle_command(self,msg):
        timing = self.servo_timing
        if timing is not None:
            start = monotonic_ns()
            cpu_start = thread_time_ns()
        input_rpm = msg.data
        # Do some sanity clipping
        input_rpm = min(max(input_rpm, self.min_rpm), self.max_rpm)
        self.desired_rpm = input_rpm
        if timing is not None:
            cpu_duration = thread_time_ns() - cpu_start
            timing.record_input('throttle', monotonic_ns() - start, cpu_duration)

    def _publish_servo_command(self):
        timing = self.servo_timing
        if timing is not None:
            callback_start = monotonic_ns()
            callback_cpu_start = thread_time_ns()
        now_ns = self.get_clock().now().nanoseconds
        # Executor jitter must not reduce the configured radians/second slew.
        # Use the timer's ROS clock; rebase without movement after a clock reset.
        elapsed = max(0, now_ns - self.last_servo_publish_ns) * 1e-9
        self.last_servo_publish_ns = now_ns
        max_delta_servo = abs(self.steering_angle_to_servo_gain * self.max_servo_speed) * elapsed
        desired_delta = self.desired_servo_position-self.last_servo
        clipped_delta = max(min(desired_delta, max_delta_servo), -max_delta_servo)
        smoothed_servo = self.last_servo + clipped_delta
        self.last_servo = smoothed_servo
        servo_msg = Float64()
        servo_msg.data = float(smoothed_servo)
        if timing is not None:
            publish_start = monotonic_ns()
            publish_cpu_start = thread_time_ns()
        self.servo_output.publish(servo_msg)
        if timing is not None:
            cpu_finished = thread_time_ns()
            finished = monotonic_ns()
            report = timing.record(callback_start, finished - callback_start,
                                   finished - publish_start,
                                   cpu_finished - callback_cpu_start,
                                   cpu_finished - publish_cpu_start)
            if report is not None:
                self.get_logger().info(report)

    def _process_servo_command(self,msg):
        timing = self.servo_timing
        if timing is not None:
            start = monotonic_ns()
            cpu_start = thread_time_ns()
        input_servo = msg.data
        # Do some sanity clipping
        input_servo = min(max(input_servo, self.min_servo), self.max_servo)
        # set the target servo position
        self.desired_servo_position = input_servo
        if timing is not None:
            cpu_duration = thread_time_ns() - cpu_start
            timing.record_input('servo', monotonic_ns() - start, cpu_duration)

def main(args=None):
    rclpy.init(args=args)
    p = ThrottleInterpolator()
    rclpy.spin(p)

if __name__ == '__main__':
    main()
