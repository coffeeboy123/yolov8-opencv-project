from ultralytics import YOLO
import cv2
import os


def main():
    model = YOLO("runs/detect/train4/weights/best.pt")

    input_folder = "data/person-dataset/test/images"
    output_folder = "results"

    os.makedirs(output_folder, exist_ok=True)

    for img_name in os.listdir(input_folder):
        img_path = os.path.join(input_folder, img_name)
        image = cv2.imread(img_path)

        if image is None:
            continue

        results = model(image)

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = result.names[cls_id]

                text = f"{label} {conf:.2f}"

                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(image, text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        save_path = os.path.join(output_folder, img_name)
        cv2.imwrite(save_path, image)

    print("모든 이미지 처리 완료")


if __name__ == "__main__":
    main()