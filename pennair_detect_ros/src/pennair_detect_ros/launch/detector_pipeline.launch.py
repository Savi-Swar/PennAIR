from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='pennair_detect_ros',
            executable='video_stream_node',
            name='video_stream_node',
            parameters=[{
                'video_path': '/data/PennAirDynamicHard.mp4',
                'scale': 0.5,
                'frame_rate': 30.0,
                'fx': 2564.3186869, 'fy': 2569.70273111, 'cx': 0.0, 'cy': 0.0
            }],
            output='screen'
        ),
        Node(
            package='pennair_detect_ros',
            executable='detector_node',
            name='detector_node',
            parameters=[{
                'radius_in': 10.0,
                'edge_gate': 0.02,
                'tex_th': 12.0,
                'min_area': 600
            }],
            output='screen'
        ),
    ])
