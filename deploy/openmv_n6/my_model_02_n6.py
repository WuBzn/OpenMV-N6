"""Six-class YOLOv8 on OpenMV N6 with the STAI-compiled NPU model.

Put my_model_02_n6.bin in ROMFS as /rom/my_model_02_n6.bin first.
The model's output is float32 [1, 10, 756]; boxes are in 192px pixel units.
"""

import time
import csi
import ml
from ml.utils import NMS, draw_predictions
from ulab import numpy as np


LABELS = ("bicycle", "bus", "car", "motorcycle", "person", "truck")
COLORS = (
    (255, 0, 0), (255, 128, 0), (0, 255, 255),
    (255, 0, 255), (0, 255, 0), (255, 255, 0),
)


class YoloV8PixelBoxes:
    def __init__(self, score_threshold=0.4, nms_threshold=0.1):
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.last_max_score = 0.0

    def __call__(self, model, inputs, outputs):
        batch, channels, anchors = model.output_shape[0]
        if batch != 1 or channels != len(LABELS) + 4:
            raise ValueError("Unexpected YOLO output shape: %s" % (model.output_shape,))
        predictions = outputs[0].reshape((channels, anchors))
        max_scores = np.max(predictions[4:, :], axis=0)
        self.last_max_score = float(np.max(max_scores))
        indices = np.nonzero(max_scores >= self.score_threshold)[0]
        if not len(indices):
            return ()

        selected = np.take(predictions, indices, axis=1)
        scores = np.max(selected[4:, :], axis=0)
        classes = np.argmax(selected[4:, :], axis=0)
        _, height, width, _ = model.input_shape[0]
        nms = NMS(width, height, inputs[0].roi)
        for i in range(selected.shape[1]):
            cx, cy, box_w, box_h = selected[0, i], selected[1, i], selected[2, i], selected[3, i]
            nms.add_bounding_box(
                cx - box_w / 2, cy - box_h / 2,
                cx + box_w / 2, cy + box_h / 2,
                scores[i], classes[i],
            )
        return nms.get_bounding_boxes(threshold=self.nms_threshold, sigma=0.1)


postprocess = YoloV8PixelBoxes(score_threshold=0.4)
model = ml.Model("/rom/my_model_02_n6.bin", postprocess=postprocess)
print("Input:", model.input_shape, "Output:", model.output_shape)

camera = csi.CSI()
camera.reset()
camera.pixformat(csi.RGB565)
camera.framesize(csi.VGA)
camera.snapshot(time=2000)

clock = time.clock()
while True:
    clock.tick()
    image = camera.snapshot()
    count = 0
    for class_id, detections in enumerate(model.predict([image])):
        if not detections:
            continue
        count += len(detections)
        boxes = [box for box, score in detections]
        scores = [score for box, score in detections]
        draw_predictions(
            image, boxes, [LABELS[class_id]] * len(boxes),
            [COLORS[class_id]] * len(boxes), scores=scores, format=None,
        )
    print("Detections:", count, "MaxScore:", round(postprocess.last_max_score, 3), "FPS:", clock.fps())
