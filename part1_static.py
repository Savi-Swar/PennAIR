import cv2, numpy as np, argparse, sys, json

def grab_shapes(img_rgb, min_pix=1500, edge_pad=18):
    # cv2 mostly BGR
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    # smooth grass, keep edges
    nice = cv2.pyrMeanShiftFiltering(bgr, sp=21, sr=51)

    # edges + close
    g = cv2.cvtColor(nice, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(g, 60, 180)
    k = np.ones((5,5), np.uint8)
    e = cv2.dilate(e, k, 2); e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, k, 2)

    H, W = e.shape
    cnts, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    out = img_rgb.copy()
    pts = []

    for c in cnts:
        if cv2.contourArea(c) < min_pix: 
            continue
        x,y,w,h = cv2.boundingRect(c)
        if x<=edge_pad or y<=edge_pad or (x+w)>=(W-edge_pad) or (y+h)>=(H-edge_pad):
            continue

        # simpler outline
        peri = cv2.arcLength(c, True)
        poly = cv2.approxPolyDP(c, 0.02*peri, True)
        cv2.drawContours(out, [poly], -1, (255,0,0), 3)

        # center
        m = cv2.moments(c)
        if m['m00'] > 0:
            cx = int(m['m10']/m['m00']); cy = int(m['m01']/m['m00'])
        else:
            (cx,cy), _r = cv2.minEnclosingCircle(c); cx,cy = int(cx),int(cy)
        pts.append((cx,cy))

    # orders it
    pts.sort(key=lambda p:(p[1],p[0]))

    # draw labels
    for i,(cx,cy) in enumerate(pts,1):
        cv2.circle(out,(cx,cy),12,(255,255,255),3)
        cv2.circle(out,(cx,cy),4,(0,0,0),-1)
        tag = f'{i}:({cx},{cy})'
        cv2.putText(out, tag, (cx+16,cy-16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(out, tag, (cx+16,cy-16),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

    return out, pts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True)
    ap.add_argument("--out", default="part1Solution.png")
    ap.add_argument("--centers_json", default="")
    ap.add_argument("--min_area", type=int, default=1500)
    ap.add_argument("--border", type=int, default=18)
    args = ap.parse_args()

    img0 = cv2.imread(args.infile)
    if img0 is None:
        print("cant read", args.infile, file=sys.stderr); sys.exit(1)

    rgb = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
    img_out, centers = grab_shapes(rgb, min_pix=args.min_area, edge_pad=args.border)

    cv2.imwrite(args.out, cv2.cvtColor(img_out, cv2.COLOR_RGB2BGR))
    print("saved", args.out)
    print("centers:")
    for i,(x,y) in enumerate(centers,1):
        print(f"{i}: ({x}, {y})")

    # print for reference
    if args.centers_json:
        with open(args.centers_json, "w") as f:
            json.dump({"centers": centers}, f, indent=2)
        print("wrote", args.centers_json)
