
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='pennair_detect_ros',
            executable='video_node',
            name='vid_pub',
            parameters=[{
                # point this at your mounted video path
                'video_path': '/ws/data/PennAirDynamicHard.mp4',
                'scale': 0.5,
                'frame_rate': 30.0,
                'fx': 2564.3186869, 'fy': 2569.70273111, 'cx': 0.0, 'cy': 0.0,
            }],
            output='screen'
        ),
        Node(
            package='pennair_detect_ros',
            executable='detect_node',
            name='detector',
            parameters=[{
                'image_topic': '/camera/image_raw',
                'out_image_topic': '/camera/detections_image',
                'centers_topic': '/camera/detections',
                'min_area': 600,
            }],
            output='screen'
        ),
    ])

