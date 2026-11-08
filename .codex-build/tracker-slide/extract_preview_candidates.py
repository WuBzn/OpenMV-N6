from pathlib import Path
import cv2

root = Path.cwd()
video = root / 'analysis/state_estimator/1108_review/road_0009_zone/road_0009_1108_15_60_tracker_zones_state.mp4'
out = root / '.codex-build/tracker-slide/preview_candidates'
out.mkdir(parents=True,exist_ok=True)
capture = cv2.VideoCapture(str(video))
if not capture.isOpened():
    raise OSError(video)
print('frames',capture.get(cv2.CAP_PROP_FRAME_COUNT),'size',capture.get(cv2.CAP_PROP_FRAME_WIDTH),capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
for source_frame in (230,236,245,293,328,381,473,475,498,499,566,639):
    capture.set(cv2.CAP_PROP_POS_FRAMES, source_frame-162)
    ok,frame = capture.read()
    if not ok:
        raise RuntimeError(f'Cannot read source frame {source_frame}')
    path=out/f'frame_{source_frame}.png'
    ok,png = cv2.imencode('.png',frame)
    if not ok:
        raise RuntimeError(f'Cannot encode source frame {source_frame}')
    path.write_bytes(png.tobytes())
    print(path)
capture.release()
