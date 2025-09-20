import cv2 as cv, numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Pose, PoseArray, Point
from visualization_msgs.msg import Marker, MarkerArray
from cv_bridge import CvBridge

def draw_label(img, text, org, fs=0.5):
    x,y = org; f = cv.FONT_HERSHEY_SIMPLEX
    cv.putText(img, text, (x+1,y+1), f, fs, (0,0,0), 3, cv.LINE_AA)
    cv.putText(img, text, (x,  y  ), f, fs, (255,255,255), 1, cv.LINE_AA)

def polygon_centroid(pts):
    x = pts[:,0]; y = pts[:,1]
    a = (x*np.roll(y,-1) - np.roll(x,-1)*y).sum()*0.5
    if abs(a) < 1e-6: c = np.mean(pts,0); return float(c[0]), float(c[1])
    cx = ((x+np.roll(x,-1))*(x*np.roll(y,-1)-np.roll(x,-1)*y)).sum()/(6*a)
    cy = ((y+np.roll(y,-1))*(x*np.roll(y,-1)-np.roll(x,-1)*y)).sum()/(6*a)
    return float(cx), float(cy)

def build_bg_lab(frame_bgr, frac=0.06):
    H,W = frame_bgr.shape[:2]; t = max(2,int(min(H,W)*frac))
    lab = cv.cvtColor(frame_bgr, cv.COLOR_BGR2LAB)
    rim = np.concatenate([lab[:t].reshape(-1,3), lab[-t:].reshape(-1,3),
                          lab[:,:t].reshape(-1,3), lab[:,-t:].reshape(-1,3)],0)
    mu, sd = rim.mean(0), rim.std(0)+1e-6
    return mu, sd

def center_from_contour(cnt):
    area = cv.contourArea(cnt)
    if area < 1: return (None, None)
    peri = cv.arcLength(cnt, True)
    approx = cv.approxPolyDP(cnt, 0.02*peri, True).reshape(-1,2).astype(np.float32)
    circ = (4*np.pi*area) / (peri*peri + 1e-6)
    (ecx, ecy), r = cv.minEnclosingCircle(cnt)
    r = float(r)
    if circ > 0.8 and len(approx) >= 6:
        return (float(ecx), float(ecy)), r
    if len(approx) in (3,4,5):
        c = polygon_centroid(approx)
        return (float(c[0]), float(c[1])), r
    (cx,cy),_,_ = cv.minAreaRect(cnt)
    return (float(cx), float(cy)), r

class CamModel:
    def __init__(self, fx, fy, cx, cy, circle_radius_in):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.R_in = float(circle_radius_in)
    def depth_from_radius_in(self, r_px):
        if r_px <= 1e-6: return None
        f_eff = 0.5*(self.fx + self.fy)
        return (f_eff * self.R_in) / r_px
    def uv_to_xyz_in(self, u, v, Z_in):
        X_in = (u - self.cx) * Z_in / self.fx
        Y_in = (v - self.cy) * Z_in / self.fy
        return X_in, Y_in, Z_in

INCH2M = 0.0254

class DetectorNode(Node):
    def __init__(self):
        super().__init__('detector_node')
        self.bridge = CvBridge()
        self.declare_parameter('radius_in', 10.0)
        self.declare_parameter('edge_gate', 0.02)
        self.declare_parameter('tex_th', 12.0)
        self.declare_parameter('min_area', 600)
        self.radius_in = float(self.get_parameter('radius_in').value)
        self.edge_gate = float(self.get_parameter('edge_gate').value)
        self.tex_th     = float(self.get_parameter('tex_th').value)
        self.min_area   = int(self.get_parameter('min_area').value)
        self.sub_img  = self.create_subscription(Image, 'camera/image_raw', self.on_image, 10)
        self.sub_info = self.create_subscription(CameraInfo, 'camera/camera_info', self.on_info, 10)
        self.pub_overlay = self.create_publisher(Image, 'detections/image_overlay', 10)
        self.pub_poses   = self.create_publisher(PoseArray, 'detections/poses', 10)
        self.pub_markers = self.create_publisher(MarkerArray, 'detections/markers', 10)
        self.cam = None
        self.mu  = None
        self.sd  = None
        self.frame_idx = 0
        self.last_info = None

    def on_info(self, info: CameraInfo):
        self.last_info = info
        fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
        self.cam = CamModel(fx, fy, cx, cy, self.radius_in)

    def on_image(self, msg: Image):
        if self.cam is None:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        H, W = frame.shape[:2]
        if self.mu is None:
            self.mu, self.sd = build_bg_lab(frame)
        else:
            m2, s2 = build_bg_lab(frame)
            self.mu = 0.95*self.mu + 0.05*m2
            self.sd = 0.95*self.sd + 0.05*s2

        lab = cv.cvtColor(frame, cv.COLOR_BGR2LAB).astype(np.float32)
        zmap = ((lab - self.mu[None,None,:]) / self.sd[None,None,:]); z2 = (zmap*zmap).sum(2)
        m_grass = (z2 <= 2.6*2.6).astype(np.uint8)*255
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        lap = cv.Laplacian(gray, cv.CV_32F, ksize=3); tex = cv.blur(lap*lap,(5,5))
        m_lowtex = (tex < self.tex_th).astype(np.uint8)*255
        mask = cv.bitwise_or(cv.bitwise_not(m_grass), m_lowtex)
        k = np.ones((5,5),np.uint8)
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, k, 1)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, k, 2)

        overlay = frame.copy()
        poses = PoseArray(); poses.header = msg.header
        markers = MarkerArray()
        m_clear = Marker(); m_clear.header = msg.header; m_clear.action = Marker.DELETEALL
        markers.markers.append(m_clear)

        cnts,_ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        idx = 0
        for cnt in cnts:
            if cv.contourArea(cnt) < self.min_area: continue
            (u,v), r_px = center_from_contour(cnt)
            if u is None: continue
            Z_in = self.cam.depth_from_radius_in(r_px)
            if Z_in is None: continue
            X_in, Y_in, Z_in = self.cam.uv_to_xyz_in(u, v, Z_in)
            ui, vi = int(round(u)), int(round(v))
            cv.circle(overlay,(ui,vi),5,(0,0,0),-1)
            cv.circle(overlay,(ui,vi),10,(255,255,255),2)
            draw_label(overlay, f"[{X_in:.1f},{Y_in:.1f},{Z_in:.1f}] in", (ui+8, vi+12))

            p = Pose()
            p.position.x = X_in * INCH2M
            p.position.y = (-Y_in) * INCH2M
            p.position.z = Z_in * INCH2M
            p.orientation.w = 1.0
            poses.poses.append(p)

            pts = cnt.reshape(-1,2)
            line = Marker()
            line.header = msg.header; line.ns = 'outlines'; line.id = idx
            line.type = Marker.LINE_STRIP; line.action = Marker.ADD
            line.scale.x = 0.002
            line.color.r, line.color.g, line.color.b, line.color.a = 1.0, 0.3, 0.0, 0.9
            for (px,py) in pts:
                Xp_in = (px - self.cam.cx) * Z_in / self.cam.fx
                Yp_in = (py - self.cam.cy) * Z_in / self.cam.fy
                q = Point()
                q.x = Xp_in * INCH2M
                q.y = (-Yp_in) * INCH2M
                q.z = Z_in * INCH2M
                line.points.append(q)
            if len(line.points) > 1:
                line.points.append(line.points[0])
            markers.markers.append(line)

            txt = Marker()
            txt.header = msg.header; txt.ns = 'labels'; txt.id = 1000 + idx
            txt.type = Marker.TEXT_VIEW_FACING; txt.action = Marker.ADD
            txt.scale.z = 0.03
            txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0,1.0,1.0,0.9
            txt.pose.position.x = p.position.x
            txt.pose.position.y = p.position.y
            txt.pose.position.z = p.position.z + 0.02
            txt.text = f"({p.position.x:.2f},{p.position.y:.2f},{p.position.z:.2f}) m"
            markers.markers.append(txt)
            idx += 1

        self.pub_poses.publish(poses)
        self.pub_markers.publish(markers)
        overlay_msg = self.bridge.cv2_to_imgmsg(overlay, encoding='bgr8')
        overlay_msg.header = msg.header
        self.pub_overlay.publish(overlay_msg)
def main():
    rclpy.init()
    node = DetectorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
