from ultralytics import YOLO


def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data="data/person-dataset/data.yaml",
        epochs=20,
        imgsz=640,
        workers=0
    )


if __name__ == "__main__":
    main()