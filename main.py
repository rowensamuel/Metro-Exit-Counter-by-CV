import subprocess, sys, os

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 0 – Fix NumPy / torch compatibility BEFORE any heavy imports
# ─────────────────────────────────────────────────────────────────────────────
def _pip(*args):
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", *args, "--quiet"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

def _pkg_version(name):
    try:
        import importlib.metadata as im
        return im.version(name)
    except Exception:
        return None

if os.environ.get("NUMPY_FIXED") != "1":
    np_ver = _pkg_version("numpy")
    if np_ver and int(np_ver.split(".")[0]) >= 2:
        print(f"[FIX] NumPy {np_ver} detected – downgrading to numpy<2 …")
        _pip("numpy<2", "--force-reinstall")
        print("[FIX] NumPy fixed. Restarting …\n")
        env = os.environ.copy()
        env["NUMPY_FIXED"] = "1"
        sys.exit(subprocess.run([sys.executable] + sys.argv, env=env).returncode)

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 – Auto-install dependencies
# ─────────────────────────────────────────────────────────────────────────────
for import_name, pip_spec in {
    "ultralytics": "ultralytics",
    "cv2":         "opencv-python",
    "numpy":       "numpy<2",
    "supervision": "supervision",
}.items():
    try:
        __import__(import_name)
    except ImportError:
        print(f"[INSTALL] Installing {pip_spec} …")
        _pip(pip_spec)

# ─────────────────────────────────────────────────────────────────────────────
#  REAL IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import cv2
import numpy as np
from collections import defaultdict, deque
from pathlib import Path
from ultralytics import YOLO
import time, warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
OUTPUT_VIDEO   = "output_compressed.mp4"
MODEL_NAME     = "yolov8n.pt"
CONFIDENCE     = 0.40
IOU            = 0.45
PROCESS_W      = 960
TRAIL_LEN      = 28
PERSON_CLASS   = 0

# Names that are never treated as input
EXCLUDED_NAMES = {"output_compressed.mp4", "output.mp4"}

EXIT_REGION_REL = np.array([
    [0.04, 0.70],
    [0.96, 0.70],
    [0.96, 0.98],
    [0.04, 0.98],
], dtype=np.float32)

# BGR colours
COL_BOX_NORMAL = (30,  40,  210)
COL_BOX_ACTIVE = (0,   30,  255)
COL_TRAIL      = (0,   200, 255)
COL_REGION     = (0,   210, 255)
COL_HUD_TXT    = (0,   255, 150)
COL_ACCENT     = (0,   230, 255)
COL_COUNT      = (30,  90,  255)
COL_ARROW      = (0,   255, 200)

# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def find_input_video():
    """Return path to the first video that is NOT our output file."""
    exts = ["*.mp4","*.MP4","*.avi","*.AVI","*.mov","*.MOV","*.mkv","*.MKV"]
    for e in exts:
        for p in sorted(Path(".").glob(e)):
            if p.name.lower() not in {n.lower() for n in EXCLUDED_NAMES}:
                return str(p)
    return None

def scale_region(rel, fw, fh):
    p = rel.copy(); p[:,0]*=fw; p[:,1]*=fh
    return p.astype(np.int32)

def point_in_poly(px, py, poly):
    n, inside, j = len(poly), False, len(poly)-1
    x, y = float(px), float(py)
    for i in range(n):
        xi,yi = float(poly[i][0]),float(poly[i][1])
        xj,yj = float(poly[j][0]),float(poly[j][1])
        if ((yi>y)!=(yj>y)) and (x<(xj-xi)*(y-yi)/(yj-yi)+xi):
            inside = not inside
        j = i
    return inside

def corner_box(img, x1, y1, x2, y2, color, t=2, arm=16):
    for (ax,ay),(bx,by) in [
        ((x1,y1),(x1+arm,y1)), ((x1,y1),(x1,y1+arm)),
        ((x2,y1),(x2-arm,y1)), ((x2,y1),(x2,y1+arm)),
        ((x1,y2),(x1+arm,y2)), ((x1,y2),(x1,y2-arm)),
        ((x2,y2),(x2-arm,y2)), ((x2,y2),(x2,y2-arm)),
    ]:
        cv2.line(img,(ax,ay),(bx,by),color,t,cv2.LINE_AA)

def pill(img, text, x, y, fg=(255,255,255), bg=(25,25,25), scale=0.45, thick=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw,th),bl = cv2.getTextSize(text,font,scale,thick)
    cv2.rectangle(img,(x-4,y-th-4),(x+tw+4,y+bl),(bg[0],bg[1],bg[2]),-1)
    cv2.putText(img,text,(x,y),font,scale,fg,thick,cv2.LINE_AA)

def draw_zone(img, poly):
    ov = img.copy()
    cv2.fillPoly(ov,[poly],(0,150,255))
    cv2.addWeighted(ov,0.16,img,0.84,0,img)
    cv2.polylines(img,[poly],True,COL_REGION,2,cv2.LINE_AA)
    cx=int(poly[:,0].mean()); cy=int(poly[:,1].mean())
    pill(img,"EXIT ZONE",cx-42,cy+6,fg=(20,220,255),bg=(15,15,15),scale=0.52)

def draw_trails(img, trails):
    for pts in trails.values():
        lst = list(pts)
        if len(lst)<2: continue
        for i in range(1,len(lst)):
            a=i/len(lst)
            c=(int(COL_TRAIL[0]*a),int(COL_TRAIL[1]*a),int(COL_TRAIL[2]*a))
            cv2.line(img,lst[i-1],lst[i],c,max(1,int(a*2)),cv2.LINE_AA)

def draw_arrow(img, cx, cy, pcx, pcy):
    dx,dy=cx-pcx,cy-pcy; d=(dx*dx+dy*dy)**0.5
    if d<4: return
    s=18/d
    cv2.arrowedLine(img,(cx,cy),(int(cx+dx*s),int(cy+dy*s)),
                    COL_ARROW,1,cv2.LINE_AA,tipLength=0.45)

def hud(img, exit_count, fps, tracked, fw, fh):
    W,H=280,148
    ov=img.copy()
    cv2.rectangle(ov,(0,0),(W,H),(8,8,8),-1)
    cv2.addWeighted(ov,0.68,img,0.32,0,img)
    fn=cv2.FONT_HERSHEY_SIMPLEX; fnd=cv2.FONT_HERSHEY_DUPLEX
    cv2.rectangle(img,(8,6),(130,24),(0,170,55),-1)
    cv2.putText(img,"  AI  ACTIVE",(10,20),fn,0.44,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(img,"METRO  EXIT  COUNTER",(8,44),fn,0.47,COL_ACCENT,1,cv2.LINE_AA)
    cv2.line(img,(8,50),(W-8,50),(55,55,55),1)
    cv2.putText(img,f"EXIT COUNT:  {exit_count:03d}",(8,84),fnd,0.70,COL_COUNT,2,cv2.LINE_AA)
    cv2.putText(img,f"TRACKED :  {tracked:02d}",(8,107),fn,0.46,COL_HUD_TXT,1,cv2.LINE_AA)
    cv2.putText(img,f"FPS     :  {fps:05.1f}",(8,125),fn,0.46,COL_HUD_TXT,1,cv2.LINE_AA)
    cv2.rectangle(img,(0,0),(W,H),COL_ACCENT,1)
    if tracked<4:   dens,dcol="LOW",   (0,200,80)
    elif tracked<8: dens,dcol="MEDIUM",(0,200,255)
    else:           dens,dcol="HIGH",  (0,50,230)
    pill(img,f"DENSITY: {dens}",fw-178,22,fg=dcol,bg=(12,12,12),scale=0.46)

# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    vpath = find_input_video()
    if vpath is None:
        print("[ERROR] No input video found in this folder.")
        print("        Place your metro video here (any .mp4 / .avi / .mov / .mkv)")
        print("        Make sure it is NOT named 'output_compressed.mp4'")
        sys.exit(1)

    print(f"[INFO] Input  video : {vpath}")
    print(f"[INFO] Output video : {OUTPUT_VIDEO}")

    print(f"[INFO] Loading {MODEL_NAME} …")
    try:
        model = YOLO(MODEL_NAME)
    except Exception:
        print("[WARN] yolov8n.pt failed – trying yolo11n.pt …")
        model = YOLO("yolo11n.pt")

    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        print(f"[ERROR] OpenCV cannot open: {vpath}")
        sys.exit(1)

    orig_w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pw      = PROCESS_W
    ph      = int(orig_h * (PROCESS_W / orig_w))
    print(f"[INFO] {orig_w}x{orig_h} @ {fps_src:.1f} fps  ({total} frames)  →  {pw}x{ph}")

    exit_poly = scale_region(EXIT_REGION_REL, pw, ph)
    writer    = cv2.VideoWriter(OUTPUT_VIDEO,
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                fps_src, (pw, ph))

    exit_ids: set   = set()
    exit_count: int = 0
    trails          = defaultdict(lambda: deque(maxlen=TRAIL_LEN))
    last_ctr: dict  = {}
    in_region: dict = {}
    fps_sm          = fps_src
    t_prev          = time.time()
    fidx            = 0

    print("[INFO] Processing … (Ctrl-C to abort)\n")
    while True:
        ok, frame = cap.read()
        if not ok: break
        fidx += 1
        frame = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_LINEAR)

        try:
            results = model.track(
                frame, persist=True, classes=[PERSON_CLASS],
                conf=CONFIDENCE, iou=IOU,
                tracker="bytetrack.yaml", verbose=False,
            )
        except Exception as e:
            print(f"\n[WARN] tracker error ({e}) – using plain detect")
            results = model.predict(
                frame, classes=[PERSON_CLASS],
                conf=CONFIDENCE, iou=IOU, verbose=False,
            )

        boxes     = results[0].boxes
        n_tracked = 0

        if boxes is not None and len(boxes) > 0:
            xyxy  = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            ids   = (boxes.id.cpu().numpy().astype(int)
                     if boxes.id is not None
                     else np.arange(fidx*1000, fidx*1000+len(xyxy)))
            n_tracked = len(ids)

            for (x1,y1,x2,y2), tid, cf in zip(xyxy, ids, confs):
                x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
                cx=(x1+x2)//2; cy=(y1+y2)//2; fx,fy=cx,y2

                trails[tid].append((cx,cy))

                in_now = point_in_poly(fx, fy, exit_poly)
                was_in = in_region.get(tid, False)
                if in_now and not was_in and tid not in exit_ids:
                    exit_ids.add(tid); exit_count += 1
                in_region[tid] = in_now

                col = COL_BOX_ACTIVE if in_now else COL_BOX_NORMAL
                corner_box(frame, x1, y1, x2, y2, col)
                pill(frame,f"ID:{tid}",x1,y1-7,fg=(255,255,255),bg=(30,30,30),scale=0.40)
                pill(frame,f"{cf:.2f}",x2-34,y1-7,fg=(190,190,190),bg=(30,30,30),scale=0.36)
                if tid in last_ctr:
                    draw_arrow(frame, cx, cy, *last_ctr[tid])
                last_ctr[tid] = (cx, cy)

        draw_trails(frame, trails)
        draw_zone(frame, exit_poly)
        hud(frame, exit_count, fps_sm, n_tracked, pw, ph)
        pill(frame,f"FRAME {fidx:05d}",pw-150,ph-10,
             fg=(140,140,140),bg=(10,10,10),scale=0.38)
        writer.write(frame)

        t_now  = time.time()
        fps_sm = 0.85*fps_sm + 0.15*(1.0/max(t_now-t_prev,1e-6))
        t_prev = t_now
        if fidx % 25 == 0:
            pct = fidx/total*100 if total else 0
            print(f"\r  frame {fidx:5d}/{total}  {pct:5.1f}%  "
                  f"exit={exit_count:3d}  fps={fps_sm:4.1f}   ",
                  end="", flush=True)

    cap.release(); writer.release()
    print(f"\n\n[DONE] Saved → {OUTPUT_VIDEO}")
    print(f"[DONE] Total people counted exiting: {exit_count}")

if __name__ == "__main__":
    main()