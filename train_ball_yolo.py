"""Fine-tune the ball class. Bundled two-image dataset is a prototype only."""
import argparse
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(Path(__file__).with_name('ball_training')/'data.yaml'))
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    from ultralytics import YOLO
    YOLO(str(Path(__file__).with_name('yolov8n.pt'))).train(
        data=args.data, epochs=args.epochs, imgsz=640, batch=1, workers=0,
        device=args.device, project=str(Path(__file__).with_name('ball_training')/'runs'),
        name='orange_ball', seed=42, plots=False)

if __name__ == '__main__':
    main()
