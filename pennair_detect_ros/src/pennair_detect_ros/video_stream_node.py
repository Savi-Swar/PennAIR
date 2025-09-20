import cv2 as cv
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

class VideoStreamNode(Node):
    def __init__(self):
        super().__init__('video_stream_node')
        self.declare_parameter('video_path', '')
        self.declare_parameter('scale', 0.5)
        self.declare_parameter('frame_rate', 30.0)
        self.declare_parameter('fx', 2564.3186869)
        self.declare_parameter('fy', 2569.70273111)
        self.declare_parameter('cx', 0.0)
        self.declare_parameter('cy', 0.0)

        path = self.get_parameter('video_path').get_parameter_value().string_value
        self.scale = float(self.get_parameter('scale').value)
        self.fps = float(self.get_parameter('frame_rate').value)
        self.fx = float(self.get_parameter('fx').value)
        self.fy = float(self.get_parameter('fy').value)
        self.cx = float(self.get_parameter('cx').value)
        self.cy = float(self.get_parameter('cy').value)

        self.cap = cv.VideoCapture(path if path else 0)
        if not self.cap.isOpened():
            raise RuntimeError(f'Cannot open video source: {path}')

        ret, first = self.cap.read()
        if not ret:
            raise RuntimeError('Could not read first frame.')
        H, W = first.shape[:2]
        self.out_w, self.out_h = max(1, int(W*self.scale)), max(1, int(H*self.scale))
        self.fx_s = self.fx * self.scale
        self.fy_s = self.fy * self.scale
        self.cx_s = self.cx * self.scale
        self.cy_s = self.cy * self.scale
        self.cap.set(cv.CAP_PROP_POS_FRAMES, 0)

        self.bridge = CvBridge()
        self.pub_img = self.create_publisher(Image, 'camera/image_raw', 10)
        self.pub_info = self.create_publisher(CameraInfo, 'camera/camera_info', 10)
        self.timer = self.create_timer(1.0/max(1e-3,self.fps), self.tick)

    def make_caminfo(self):
        info = CameraInfo()
        info.height = self.out_h
        info.width  = self.out_w
        info.k = [self.fx_s, 0.0, self.cx_s,
                  0.0, self.fy_s, self.cy_s,
                  0.0, 0.0, 1.0]
        info.d = []
        info.r = [1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0]
        info.p = [self.fx_s, 0.0, self.cx_s, 0.0,
                  0.0, self.fy_s, self.cy_s, 0.0,
                  0.0, 0.0,       1.0,     0.0]
        info.distortion_model = 'none'
        return info

    def tick(self):
        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv.CAP_PROP_POS_FRAMES, 0)
            return
        if self.scale != 1.0:
            frame = cv.resize(frame, (self.out_w, self.out_h), cv.INTER_AREA)

        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_frame'
        info = self.make_caminfo()
        info.header = msg.header

        self.pub_img.publish(msg)
        self.pub_info.publish(info)

def main():
    rclpy.init()
    node = VideoStreamNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
