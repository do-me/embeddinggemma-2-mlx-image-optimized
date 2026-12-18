"""Check the per-process counter filter and timing windows without hardware."""

import unittest
from unittest.mock import Mock, patch

from benchmark_devices import measure, metal_times


class DeviceTests(unittest.TestCase):
    @patch("benchmark_devices.os.getpid", return_value=123)
    @patch("benchmark_devices.subprocess.check_output")
    def test_extract_only_this_process(self, output, _pid):
        def client(pid, count):
            return (
                "+-o AGXDeviceUserClient\n"
                f' "AppUsage" = ({{"accumulatedGPUTime"={count}}})\n'
                f' "IOUserClientCreator" = "pid {pid}, python"\n'
            )

        output.return_value = client(1234, 99) + client(123, 7) + client(123, 8)
        self.assertEqual(metal_times(), [7, 8])
        output.return_value = client(1234, 99)
        self.assertEqual(metal_times(), [])

    @patch("benchmark_devices.metal_times", side_effect=[[10], [25]])
    def test_fixed_window(self, _counter):
        work = Mock()
        result = measure("image", work, 3)
        self.assertEqual(work.call_count, 3)
        self.assertEqual(result["metal_before"], [10])
        self.assertEqual(result["metal_after"], [25])

    @patch("benchmark_devices.metal_times", return_value=[])
    @patch("benchmark_devices.select.select", side_effect=[([], [], []), ([1], [], [])])
    def test_stop_on_input(self, _select, _counter):
        work = Mock()
        self.assertEqual(measure("concurrent", work)["calls"], 1)
        work.assert_called_once()
