import cv2 as cv, numpy as np
def grab_centers(bgr, min_area=600):
    g = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    e = cv.Canny(cv.GaussianBlur(g,(5,5),0.8), 90, 180)
    k = np.ones((5,5),np.uint8)
    m = cv.morphologyEx(e, cv.MORPH_CLOSE, k, 2)
    out = bgr.copy(); pts=[]
    cnts,_ = cv.findContours(m, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv.contourArea(c) < min_area: continue
        approx = cv.approxPolyDP(c, 0.02*cv.arcLength(c,True), True)
        cv.drawContours(out,[approx],-1,(0,0,255),2)
        M = cv.moments(c)
        if M['m00']>0:
            cx,cy = int(M['m10']/M['m00']), int(M['m01']/M['m00'])
            pts.append((cx,cy))
            cv.circle(out,(cx,cy),5,(0,0,0),-1)
            cv.circle(out,(cx,cy),10,(255,255,255),2)
    return out, pts
