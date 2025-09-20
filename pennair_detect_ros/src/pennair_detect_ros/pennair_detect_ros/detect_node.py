#!/usr/bin/env python3
# pyright: reportMissingImports=false
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
from .detect_core import grab_centers

class Detect(Node):
    def __init__(self):
        super().__init__('detector')
        self.declare_parameter('image_topic','/camera/image_raw')
        self.declare_parameter('out_image_topic','/camera/detections_image')
        self.declare_parameter('centers_topic','/camera/detections')
        self.declare_parameter('min_area',600)
        self.in_t  = self.get_parameter('image_topic').value
        self.out_t = self.get_parameter('out_image_topic').value
        self.pt_t  = self.get_parameter('centers_topic').value
        self.min_a = int(self.get_parameter('min_area').value)
        self.br = CvBridge()
        self.sub = self.create_subscription(Image, self.in_t, self.cb, 10)
        self.pub_img = self.create_publisher(Image, self.out_t, 10)
        self.pub_pts = self.create_publisher(Float32MultiArray, self.pt_t, 10)
    def cb(self, msg: Image):
        frame = self.br.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        overlay, pts = grab_centers(frame, self.min_a)
        flat=[];  [flat.extend((float(x),float(y))) for (x,y) in pts]
        arr = Float32MultiArray(data=flat)
        out = self.br.cv2_to_imgmsg(overlay, encoding='bgr8'); out.header = msg.header
        self.pub_img.publish(out); self.pub_pts.publish(arr)

def main():
    rclpy.init(); n = Detect()
    try: rclpy.spin(n)
    finally: n.destroy_node(); rclpy.shutdown()

if __name__=='__main__': main()
