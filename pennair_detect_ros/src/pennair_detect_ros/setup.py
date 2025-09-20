from setuptools import setup, find_packages
package_name = 'pennair_detect_ros'
setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=('test',)),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/pennair_launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='you',
    description='PennAIR video pub + detect nodes',
    entry_points={
        'console_scripts': [
            'video_node = pennair_detect_ros.video_node:main',
            'detect_node = pennair_detect_ros.detect_node:main',
        ],
    },
)
