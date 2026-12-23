import os
import shutil
from pathlib import Path
from launch import LaunchDescription
from launch.actions import ExecuteProcess


def generate_launch_description() -> LaunchDescription:
    root = Path(__file__).resolve().parent
    python = os.environ.get('HAIC_PYTHON') or shutil.which('python3')
    return LaunchDescription([ExecuteProcess(
        cmd=[python, '-u', str(root / script)],
        cwd=str(root.parent), output='screen',
        additional_env={'ROS_LOCALHOST_ONLY': os.environ.get('HAIC_LOCALHOST_ONLY','1')},
    ) for script in ('gait_node.py', 'localization_node.py')])
