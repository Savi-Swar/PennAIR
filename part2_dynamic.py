import cv2 as cv, numpy as np, argparse
from pathlib import Path

def draw_label(img, text, org, fs=0.5):
    # draw tiny label, readable on anything
    x,y = org; f = cv.FONT_HERSHEY_SIMPLEX
    cv.putText(img, text, (x+1,y+1), f, fs, (0,0,0), 3, cv.LINE_AA)
    cv.putText(img, text, (x,  y  ), f, fs, (255,255,255), 1, cv.LINE_AA)

def polygon_centroid(pts):
    # polygon center math; if skinny, mean
    x = pts[:,0]; y = pts[:,1]
    a = (x*np.roll(y,-1) - np.roll(x,-1)*y).sum()*0.5
    if abs(a) < 1e-6: c = np.mean(pts,0); return float(c[0]), float(c[1])
    cx = ((x+np.roll(x,-1))*(x*np.roll(y,-1)-np.roll(x,-1)*y)).sum()/(6*a)
    cy = ((y+np.roll(y,-1))*(x*np.roll(y,-1)-np.roll(x,-1)*y)).sum()/(6*a)
    return float(cx), float(cy)

def build_bg_lab(frame_bgr, frac=0.06):
    # take frame rim, get LAB mean/std
    H,W = frame_bgr.shape[:2]; t = max(2,int(min(H,W)*frac))
    lab = cv.cvtColor(frame_bgr, cv.COLOR_BGR2LAB)
    rim = np.concatenate([lab[:t].reshape(-1,3), lab[-t:].reshape(-1,3),
                          lab[:,:t].reshape(-1,3), lab[:,-t:].reshape(-1,3)],0)
    mu, sd = rim.mean(0), rim.std(0)+1e-6
    return mu, sd

def center_from_contour(cnt):
    # pick center: circle > poly > rect
    area = cv.contourArea(cnt)
    if area < 1: return None
    peri = cv.arcLength(cnt, True)
    approx = cv.approxPolyDP(cnt, 0.02*peri, True).reshape(-1,2).astype(np.float32)
    circ = (4*np.pi*area) / (peri*peri + 1e-6)
    if circ > 0.8 and len(approx) >= 6:
        (cx,cy),_ = cv.minEnclosingCircle(cnt); return cx,cy
    if len(approx) in (3,4,5): return polygon_centroid(approx)
    (cx,cy),_,_ = cv.minAreaRect(cnt); return float(cx), float(cy)

def detect_frame(frame_bgr, mu, sd, min_area=600, z=2.6, tex_th=12.0, edge_gate=0.02):
    H,W = frame_bgr.shape[:2]

    # color vs bg using LAB zscore
    lab = cv.cvtColor(frame_bgr, cv.COLOR_BGR2LAB).astype(np.float32)
    zmap = (lab - mu[None,None,:]) / sd[None,None,:]
    z2 = (zmap*zmap).sum(2)
    m_grass = (z2 <= z*z).astype(np.uint8)*255

    # texture mask; grass busy, shapes calm
    gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
    lap = cv.Laplacian(gray, cv.CV_32F, ksize=3); tex = cv.blur(lap*lap,(5,5))
    m_lowtex = (tex < tex_th).astype(np.uint8)*255

    # combine masks, tidy a bit
    mask = cv.bitwise_or(cv.bitwise_not(m_grass), m_lowtex)
    k = np.ones((5,5),np.uint8)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, k, 1)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, k, 2)

    overlay = frame_bgr.copy(); centers = []
    cnts,_ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        if cv.contourArea(cnt) < min_area: continue
        cv.drawContours(overlay,[cnt],-1,(0,128,255),1)  # light outline

        # many edges inside? maybe split two
        parent = np.zeros((H,W),np.uint8); cv.drawContours(parent,[cnt],-1,255,-1)
        canny = cv.Canny(cv.GaussianBlur(gray,(5,5),0.8), 90, 180)
        ed = cv.countNonZero(cv.bitwise_and(canny,parent))/max(1,cv.countNonZero(parent))
        did_split = False

        if ed >= edge_gate:
            # watershed seeds from distance peaks
            inner = cv.bitwise_and(cv.bitwise_not(canny), parent)
            dist = cv.distanceTransform(inner, cv.DIST_L2, 3)
            _,peaks = cv.threshold(dist, 0.5*dist.max(), 255, cv.THRESH_BINARY)
            peaks = peaks.astype(np.uint8)
            scnts,_ = cv.findContours(peaks, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            scnts = sorted(scnts, key=cv.contourArea, reverse=True)[:2]
            if len(scnts)==2:
                markers = np.zeros((H,W), np.int32)
                for i,c in enumerate(scnts,1): cv.drawContours(markers,[c],-1,i,-1)
                img3 = cv.cvtColor(gray, cv.COLOR_GRAY2BGR); cv.watershed(img3, markers)
                m1 = cv.bitwise_and((markers==1).astype(np.uint8)*255, parent)
                m2 = cv.bitwise_and((markers==2).astype(np.uint8)*255, parent)
                if cv.countNonZero(m1)>=min_area and cv.countNonZero(m2)>=min_area:
                    for m in (m1,m2):
                        cc,_ = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
                        for c in cc:
                            if cv.contourArea(c) < min_area: continue
                            cv.drawContours(overlay,[c],-1,(0,0,255),2)
                            ctr = center_from_contour(c)
                            if ctr is not None:
                                x,y = int(round(ctr[0])), int(round(ctr[1]))
                                centers.append((x,y))
                                cv.circle(overlay,(x,y),5,(0,0,0),-1)
                                cv.circle(overlay,(x,y),10,(255,255,255),2)
                                draw_label(overlay, f"({x},{y})", (x+8,y-8))
                    did_split = True

        if not did_split:
            # keep one blob, normal center path
            cv.drawContours(overlay,[cv.approxPolyDP(cnt,0.02*cv.arcLength(cnt,True),True)],-1,(0,0,255),2)
            ctr = center_from_contour(cnt)
            if ctr is not None:
                x,y = int(round(ctr[0])), int(round(ctr[1]))
                centers.append((x,y))
                cv.circle(overlay,(x,y),5,(0,0,0),-1)
                cv.circle(overlay,(x,y),10,(255,255,255),2)
                draw_label(overlay, f"({x},{y})", (x+8,y-8))

    # small count on top-left
    draw_label(overlay, f"Detections: {len(centers)}", (12,28), fs=0.8)
    return overlay, centers

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--out", default="part2Solution.mp4")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--print-centers", dest="print_centers", action="store_true")
    args = ap.parse_args()

    cap = cv.VideoCapture(str(Path(args.infile)))
    ok, first = cap.read()
    if not ok: raise RuntimeError("Could not read first frame.")
    W = int(cap.get(cv.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv.CAP_PROP_FPS) or 30.0
    out_w, out_h = max(1,int(W*args.scale)), max(1,int(H*args.scale))
    writer = cv.VideoWriter(args.out, cv.VideoWriter_fourcc(*"mp4v"), fps, (out_w,out_h))

    if args.scale != 1.0: first = cv.resize(first,(out_w,out_h),cv.INTER_AREA)
    mu,sd = build_bg_lab(first)
    frame_idx = 0
    cap.set(cv.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, frame = cap.read()
        if not ret: break
        if args.scale != 1.0: frame = cv.resize(frame,(out_w,out_h),cv.INTER_AREA)

        # slow background update, track lighting drift
        m2,s2 = build_bg_lab(frame); mu = 0.95*mu + 0.05*m2; sd = 0.95*sd + 0.05*s2

        overlay, centers = detect_frame(frame, mu, sd)
        writer.write(overlay)
        if args.print_centers: print(f"{frame_idx}: {centers}")

        if args.preview:
            cv.imshow("PennAir Dynamic", overlay)
            if cv.waitKey(1) & 0xFF == ord('q'): break
        frame_idx += 1

    cap.release(); writer.release()
    if args.preview: cv.destroyAllWindows()
    print(f"saved {args.out}")

if __name__ == "__main__":
    main()
