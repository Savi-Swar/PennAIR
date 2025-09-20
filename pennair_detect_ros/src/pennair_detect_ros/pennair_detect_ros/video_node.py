#!/usr/bin/env python3
import cv2 as cv, rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

class VidPub(Node):
    def __init__(self):
        super().__init__('vid_pub')
        self.declare_parameter('video_path',''); self.declare_parameter('scale',0.5)
        self.declare_parameter('frame_rate',30.0)
        self.declare_parameter('fx',2564.3186869); self.declare_parameter('fy',2569.70273111)
        self.declare_parameter('cx',0.0); self.declare_parameter('cy',0.0)
        p = self.get_parameter('video_path').get_parameter_value().string_value
        self.s   = float(self.get_parameter('scale').value)
        self.fps = float(self.get_parameter('frame_rate').value)
        self.fx  = float(self.get_parameter('fx').value); self.fy = float(self.get_parameter('fy').value)
        self.cx  = float(self.get_parameter('cx').value); self.cy = float(self.get_parameter('cy').value)
        self.cap = cv.VideoCapture(p if p else 0)
        if not self.cap.isOpened(): raise RuntimeError(f'cant open video: {p}')
        ok, first = self.cap.read()
        if not ok: raise RuntimeError('no first frame')
        H,W = first.shape[:2]
        self.out_w,self.out_h = max(1,int(W*self.s)), max(1,int(H*self.s))
        self.fx_s,self.fy_s,self.cx_s,self.cy_s = self.fx*self.s,self.fy*self.s,self.cx*self.s,self.cy*self.s
        self.cap.set(cv.CAP_PROP_POS_FRAMES,0)
        self.br = CvBridge()
        self.pub_img  = self.create_publisher(Image,'/camera/image_raw',10)
        self.pub_info = self.create_publisher(CameraInfo,'/camera/camera_info',10)
        self.timer = self.create_timer(1.0/max(1e-3,self.fps), self.tick)

    def _info(self):
        c = CameraInfo()
        c.height = int(self.out_h)
        c.width  = int(self.out_w)
        # all floats (no ints) per message contract
        c.k = [float(self.fx_s), 0.0, float(self.cx_s),
               0.0, float(self.fy_s), float(self.cy_s),
               0.0, 0.0, 1.0]
        c.d = []  # no distortion
        c.r = [1.0, 0.0, 0.0,
               0.0, 1.0, 0.0,
               0.0, 0.0, 1.0]
        c.p = [float(self.fx_s), 0.0, float(self.cx_s), 0.0,
               0.0, float(self.fy_s), float(self.cy_s), 0.0,
               0.0, 0.0, 1.0, 0.0]
        c.distortion_model = 'none'
        return c

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            self.cap.set(cv.CAP_PROP_POS_FRAMES,0)
            return
        if self.s != 1.0:
            frame = cv.resize(frame,(self.out_w,self.out_h),cv.INTER_AREA)
        msg = self.br.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_frame'
        info = self._info(); info.header = msg.header
        self.pub_img.publish(msg); self.pub_info.publish(info)

def main():
    rclpy.init(); n = VidPub()
    try:
        rclpy.spin(n)
    finally:
        n.destroy_node(); rclpy.shutdown()

if __name__=='__main__':
    main()
