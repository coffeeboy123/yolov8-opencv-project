# YOLOv8 기반 Person Detection 프로젝트

## 1. 프로젝트 개요

본 프로젝트는 YOLOv8 모델과 OpenCV를 활용하여 이미지 내 사람(person) 객체를 탐지하고 시각화하는 것을 목표로 한다.
Roboflow에서 제공하는 데이터셋을 활용하여 모델을 학습하고, 학습된 모델을 이용해 실제 이미지에서 객체를 검출하는 과정을 수행하였다.

---

## 2. 개발 환경

* Python 3.13
* PyTorch (CUDA 11.8, GPU: NVIDIA RTX 2070)
* Ultralytics YOLOv8
* OpenCV
* Matplotlib

---

## 3. 프로젝트 구조

```
yolov8-opencv-project/
├─ data/
│  └─ person-dataset/
│     ├─ train/
│     ├─ valid/
│     ├─ test/
│     └─ data.yaml
├─ src/
│  ├─ train.py
│  └─ predict.py
├─ runs/
├─ results/
├─ venv/
├─ README.md
└─ requirements.txt
```

---

## 4. 데이터셋

* 출처: Roboflow Universe
* 클래스: 1개 (Person)
* 데이터 수:

  * Train: 약 1,469장
  * Validation: 약 1,071장
  * Test: 5장

### data.yaml

```yaml
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 1
names: ['Persona']
```

---

## 5. 모델 학습

### 학습 코드

```python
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
```

---

## 6. 데이터 증강 (Data Augmentation)

본 프로젝트에서는 별도의 데이터 증강 코드를 작성하지 않았으며, YOLOv8의 기본 데이터 증강 기능을 활용하였다.

YOLOv8은 학습 과정에서 다음과 같은 증강을 자동으로 적용한다:

* Mosaic augmentation
* Horizontal flip
* Color jitter (brightness, saturation, hue)

---

## 7. 학습 결과

### 성능 지표

* Precision: 0.828 
* Recall: 0.734 
* mAP@50: 0.821
* mAP@50-95: 0.556

### 결과 해석

* 높은 Precision은 모델이 사람 객체를 비교적 정확하게 검출함을 의미한다.
* Recall 값은 일부 객체를 놓치는 경우가 존재함을 나타낸다.
* mAP@50이 0.821로 나타나 전체적인 객체 탐지 성능이 우수함을 확인할 수 있다.
* mAP@50-95가 0.556로 상대적으로 낮은 것은 bounding box 위치 정밀도가 개선될 여지가 있음을 의미한다.

---

## 8. 객체 탐지 및 시각화

### 추론 코드 (OpenCV 활용)

```python
import cv2
from ultralytics import YOLO
import os

def main():
    model = YOLO("runs/detect/train4/weights/best.pt")

    input_folder = "data/person-dataset/test/images"
    output_folder = "results"

    os.makedirs(output_folder, exist_ok=True)

    for img_name in os.listdir(input_folder):
        img_path = os.path.join(input_folder, img_name)
        image = cv2.imread(img_path)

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

if __name__ == "__main__":
    main()
```

---

## 9. 결론

본 프로젝트를 통해 YOLOv8 기반 객체 탐지 모델을 학습하고, 실제 이미지에서 사람 객체를 검출하는 전체 파이프라인을 구축하였다.
비교적 짧은 학습(20 epochs)에도 불구하고 높은 mAP@50 성능을 확보하였으며, 향후 데이터 증강 강화 및 epoch 증가를 통해 성능 개선이 가능하다.

---

## 10. 향후 개선 방향

* Epoch 증가 (30~50)
* 데이터 증강 강화
* 더 큰 모델 (YOLOv8s, YOLOv8m) 적용
* 다양한 환경 데이터 추가

```
```
