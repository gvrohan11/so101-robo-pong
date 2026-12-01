# Orange ping-pong ball model

The starter dataset has ONE labeled product photo (six balls) for training and ONE
desk screenshot (one ball) for validation. These cannot establish reliable accuracy.
The desk screenshot was cropped to the camera image; it still contains old overlay
marks away from the ball. Replace it with raw camera images for real evaluation.
No validation frames or augmentations of them are included in training.

Run `python train_ball_yolo.py --epochs 30` to train a nano detection model.
Use `python ball_detector.py --camera 1 --weights ball_training/runs/orange_ball/weights/best.pt`
to test the first run. Later runs get numbered directories. Custom mode reports
learned class detections with color/shape screening; default mode still uses COCO
plus color detection. Prototype weights are not automatically promoted to defaults.

Press s in the viewer to save a raw frame under unlabeled/. Collect distinct scenes:
scattered/touching balls, near/far, bright/shadowed, partial occlusion, and empty
scenes with hands, keys, orange packaging. Label every visible ball with class 0,
orange_ping_pong_ball, using YOLO normalized bounding boxes. Empty scenes have empty
label files. Keep separate scenes for validation, not adjacent copies of training
frames. Do not train on detector overlays or treat automatic detections as truth.

One camera and one display window are used. Annotations are shown on their source
frame; the display refreshes at inference rate while capture drops intermediate
frames. Radius is estimated for drawing/shape ratios, not a fixed distance gate.
Very small blobs still need enough edge pixels to fit a meaningful shape.
