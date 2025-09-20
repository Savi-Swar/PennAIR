import cv2 as cv, numpy as np, argparse
from pathlib import Path

def draw_tag(img, txt, org, fs=0.5):
    # tiny label, readable
    x, y = org; f = cv.FONT_HERSHEY_SIMPLEX
    cv.putText(img, txt, (x+1, y+1), f, fs, (0,0,0), 3, cv.LINE_AA)
    cv.putText(img, txt, (x,   y  ), f, fs, (255,255,255), 1, cv.LINE_AA)

def poly_ctr(pts):
    # polygon center; if skinny then mean
    x = pts[:,0]; y = pts[:,1]
    a = (x*np.roll(y,-1) - np.roll(x,-1)*y).sum()*0.5
    if abs(a) < 1e-6:
        c = np.mean(pts,0); return float(c[0]), float(c[1])
    cx = ((x+np.roll(x,-1))*(x*np.roll(y,-1)-np.roll(x,-1)*y)).sum()/(6*a)
    cy = ((y+np.roll(y,-1))*(x*np.roll(y,-1)-np.roll(x,-1)*y)).sum()/(6*a)
    return float(cx), float(cy)

def bg_lab(bgr, frac=0.06):
    # rim stats in LAB
    H, W = bgr.shape[:2]; t = max(2, int(min(H, W)*frac))
    lab = cv.cvtColor(bgr, cv.COLOR_BGR2LAB)
    rim = np.concatenate([
        lab[:t].reshape(-1,3), lab[-t:].reshape(-1,3),
        lab[:,:t].reshape(-1,3), lab[:,-t:].reshape(-1,3)
    ], 0)
    mu = rim.mean(0); sd = rim.std(0) + 1e-6
    return mu, sd

def cnt_center(cnt):
    # center: circle or poly or rect
    a = cv.contourArea(cnt)
    if a < 1: return (None, None), 0.0
    p = cv.arcLength(cnt, True)
    poly = cv.approxPolyDP(cnt, 0.02*p, True).reshape(-1,2).astype(np.float32)
    circ = (4*np.pi*a) / (p*p + 1e-6)
    (ecx, ecy), r = cv.minEnclosingCircle(cnt); r = float(r)
    if circ > 0.8 and len(poly) >= 6:
        return (float(ecx), float(ecy)), r
    if len(poly) in (3,4,5):
        c = poly_ctr(poly); return (float(c[0]), float(c[1])), r
    (cx, cy), _, _ = cv.minAreaRect(cnt); return (float(cx), float(cy)), r

# 3D model
class Cam:
    # simple pinhole with known circle size (in)
    def __init__(self, fx, fy, cx, cy, radius_in):
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.R = float(radius_in)

    def depth_from_r(self, r_px):
        # Z = f * R / r
        if r_px <= 1e-6: return None
        f_eff = 0.5*(self.fx + self.fy)
        return (f_eff * self.R) / r_px

    def uv_to_xyz(self, u, v, Z):
        X = (u - self.cx) * Z / self.fx
        Y = (v - self.cy) * Z / self.fy
        return X, Y, Z

# per-frame
def run_frame(bgr, mu, sd, cam: Cam,
              min_area=600, z=2.6, tex_th=12.0, edge_gate=0.02):
    H, W = bgr.shape[:2]

    # color vs bg (LAB zscore)
    lab = cv.cvtColor(bgr, cv.COLOR_BGR2LAB).astype(np.float32)
    zmap = (lab - mu[None,None,:]) / sd[None,None,:]
    z2 = (zmap*zmap).sum(2)
    m_grass = (z2 <= z*z).astype(np.uint8)*255

    # texture mask (grass busy)
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    lap = cv.Laplacian(gray, cv.CV_32F, ksize=3)
    tex = cv.blur(lap*lap, (5,5))
    m_lowtex = (tex < tex_th).astype(np.uint8)*255

    # combine + clean
    mask = cv.bitwise_or(cv.bitwise_not(m_grass), m_lowtex)
    k = np.ones((5,5), np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN,  k, 1)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, k, 2)

    out = bgr.copy(); rows = []
    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        if cv.contourArea(cnt) < min_area: 
            continue
        cv.drawContours(out, [cnt], -1, (0,128,255), 1)  # faint outline

        # heavy edges inside? maybe two blobs
        fill = np.zeros((H,W), np.uint8); cv.drawContours(fill, [cnt], -1, 255, -1)
        canny = cv.Canny(cv.GaussianBlur(gray,(5,5),0.8), 90, 180)
        ed = cv.countNonZero(cv.bitwise_and(canny, fill)) / max(1, cv.countNonZero(fill))
        split = False

        def emit(c):
            nonlocal out, rows
            cv.drawContours(out, [c], -1, (0,0,255), 2)
            (u,v), r_px = cnt_center(c)
            if u is None: return
            Z = cam.depth_from_r(r_px)
            if Z is None: return
            X, Y, Z = cam.uv_to_xyz(u, v, Z)
            xi, yi = int(round(u)), int(round(v))
            cv.circle(out, (xi,yi), 5, (0,0,0), -1)
            cv.circle(out, (xi,yi),10, (255,255,255), 2)
            draw_tag(out, f"({xi},{yi}) px", (xi+8, yi-8))
            draw_tag(out, f"[{X:.1f},{Y:.1f},{Z:.1f}] in", (xi+8, yi+12))
            rows.append({"u":u,"v":v,"r_px":r_px,"X_in":X,"Y_in":Y,"Z_in":Z})

        if ed >= edge_gate:
            inner = cv.bitwise_and(cv.bitwise_not(canny), fill)
            dist = cv.distanceTransform(inner, cv.DIST_L2, 3)
            _, peaks = cv.threshold(dist, 0.5*dist.max(), 255, cv.THRESH_BINARY)
            peaks = peaks.astype(np.uint8)
            seeds, _ = cv.findContours(peaks, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            seeds = sorted(seeds, key=cv.contourArea, reverse=True)[:2]
            if len(seeds) == 2:
                marks = np.zeros((H,W), np.int32)
                for i, s in enumerate(seeds, 1): cv.drawContours(marks, [s], -1, i, -1)
                tmp = cv.cvtColor(gray, cv.COLOR_GRAY2BGR); cv.watershed(tmp, marks)
                for val in (1,2):
                    sub = cv.bitwise_and((marks==val).astype(np.uint8)*255, fill)
                    if cv.countNonZero(sub) < min_area: continue
                    cc, _ = cv.findContours(sub, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
                    for c2 in cc:
                        if cv.contourArea(c2) < min_area: continue
                        emit(c2)
                split = True

        if not split:
            approx = cv.approxPolyDP(cnt, 0.02*cv.arcLength(cnt, True), True)
            cv.drawContours(out, [approx], -1, (0,0,255), 2)
            emit(cnt)

    draw_tag(out, f"Detections: {len(rows)}", (12,28), fs=0.8)
    return out, rows

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--infile", required=True)
    p.add_argument("--out", default="part4.mp4")
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--print-centers", dest="print_centers", action="store_true")
    # camera stuff
    p.add_argument("--fx", type=float, default=2564.3186869)
    p.add_argument("--fy", type=float, default=2569.70273111)
    p.add_argument("--cx", type=float, default=0.0)
    p.add_argument("--cy", type=float, default=0.0)
    p.add_argument("--radius_in", type=float, default=10.0)
    args = p.parse_args()

    cap = cv.VideoCapture(str(Path(args.infile)))
    ok, first = cap.read()
    if not ok: raise RuntimeError("cant read first frame")

    W = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv.CAP_PROP_FPS) or 30.0
    out_w, out_h = max(1,int(W*args.scale)), max(1,int(H*args.scale))
    writer = cv.VideoWriter(args.out, cv.VideoWriter_fourcc(*"mp4v"), fps, (out_w,out_h))

    # scale image and intrinsics together
    if args.scale != 1.0:
        first = cv.resize(first, (out_w,out_h), cv.INTER_AREA)
        fx_s, fy_s = args.fx*args.scale, args.fy*args.scale
        cx_s, cy_s = args.cx*args.scale, args.cy*args.scale
    else:
        fx_s, fy_s, cx_s, cy_s = args.fx, args.fy, args.cx, args.cy

    cam = Cam(fx_s, fy_s, cx_s, cy_s, radius_in=args.radius_in)
    mu, sd = bg_lab(first)
    idx = 0
    cap.set(cv.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, frame = cap.read()
        if not ret: break
        if args.scale != 1.0:
            frame = cv.resize(frame, (out_w,out_h), cv.INTER_AREA)

        # slow bg update
        m2, s2 = bg_lab(frame)
        mu = 0.95*mu + 0.05*m2
        sd = 0.95*sd + 0.05*s2

        vis, rows = run_frame(frame, mu, sd, cam)
        writer.write(vis)

        if args.print_centers and rows:
            txts = [f"pix({r['u']:.1f},{r['v']:.1f},{r['r_px']:.1f})  "
                    f"XYZin({r['X_in']:.2f},{r['Y_in']:.2f},{r['Z_in']:.2f})"
                    for r in rows]
            print(f"{idx}: " + ";  ".join(txts))

        if args.preview:
            cv.imshow("dyn 3D", vis)
            if cv.waitKey(1) & 0xFF == ord('q'): break

        idx += 1

    cap.release(); writer.release()
    if args.preview: cv.destroyAllWindows()
    print("saved", args.out)

if __name__ == "__main__":
    main()
