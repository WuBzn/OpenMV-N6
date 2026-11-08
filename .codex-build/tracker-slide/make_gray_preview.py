"""Export one 1108 tracker frame where a prediction-only gray box is visible."""
import csv
import importlib.util
from pathlib import Path
import cv2

root = Path.cwd()
source_frame = 473
video = root / 'videos/openmv_n6/1108/road_0009.mp4'
csv_path = root / '.codex-build/tracker-slide/road_0009_1108_raw_vs_kf.csv'
output = root / 'analysis/kf_compare/1108_tracker_figures/tracker_gray_preview.png'
spec = importlib.util.spec_from_file_location(
    'replay_n6_mjpeg',root/'analysis/1106_tracker_test/n6_replay/replay_n6_mjpeg.py')
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

capture = cv2.VideoCapture(str(video))
if not capture.isOpened():
    raise OSError(video)
capture.set(cv2.CAP_PROP_POS_FRAMES,source_frame)
ok,frame = capture.read()
fps = capture.get(cv2.CAP_PROP_FPS)
capture.release()
if not ok:
    raise RuntimeError(f'Cannot read frame {source_frame}')

with csv_path.open(encoding='utf-8',newline='') as handle:
    tracks = [r for r in csv.DictReader(handle) if int(r['source_frame']) == source_frame]
if not any(r['matched']=='0' for r in tracks):
    raise RuntimeError('Selected frame lacks a predicted track')
frame = cv2.resize(frame,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
occupied = []
for row in sorted(tracks,key=lambda r:float(r['kf_y'])):
    box = tuple(float(row[f'kf_{name}']) for name in ('x','y','w','h'))
    box = replay.tracker.clip_box(box,frame.shape[1]//2,frame.shape[0]//2)
    if box is None:
        continue
    matched = row['matched']=='1'
    class_id = replay.tracker.LABELS.index(row['class_name'])
    color = tuple(reversed(replay.tracker.COLORS[class_id])) if matched else (155,155,155)
    label = f"{row['class_name']} #{row['track_id']}" + ('' if matched else ' PRED')
    x,y,w,h = box
    left,top,right,bottom = round(2*x),round(2*y),round(2*(x+w)),round(2*(y+h))
    cv2.rectangle(frame,(left,top),(right,bottom),color,3,cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width,text_height),baseline = cv2.getTextSize(label,font,0.68,1)
    label_width,label_height = text_width+12,text_height+baseline+10
    label_x = max(4,min(left,frame.shape[1]-label_width-4))
    label_y = max(68,top-label_height-6)
    for _ in range(5):
        rect=(label_x,label_y,label_x+label_width,label_y+label_height)
        if not any(rect[0]<r[2] and rect[2]>r[0] and rect[1]<r[3] and rect[3]>r[1]
                   for r in occupied):
            break
        label_y=max(68,label_y-label_height-4)
    occupied.append((label_x,label_y,label_x+label_width,label_y+label_height))
    cv2.rectangle(frame,(label_x,label_y),(label_x+label_width,label_y+label_height),
                  (12,12,12),-1)
    cv2.putText(frame,label,(label_x+6,label_y+text_height+5),font,0.68,color,1,cv2.LINE_AA)

cv2.rectangle(frame,(0,0),(frame.shape[1],66),(14,14,14),-1)
cv2.putText(frame,f'TRACKER  |  11/08  |  t={source_frame/fps:.2f}s',
            (22,43),cv2.FONT_HERSHEY_SIMPLEX,0.82,(255,255,255),2,cv2.LINE_AA)
cv2.putText(frame,'GRAY = PREDICTION',
            (frame.shape[1]-350,43),cv2.FONT_HERSHEY_SIMPLEX,0.72,(190,190,190),1,cv2.LINE_AA)
encoded,png = cv2.imencode('.png',frame)
if not encoded:
    raise RuntimeError('PNG encoding failed')
output.write_bytes(png.tobytes())
print(output)
