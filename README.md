# Bone Fracture & Implant Detection using YOLOv8

X-ray 의료 영상에서 골절(Fracture), 임플란트(Implant), 알파벳 마커(Alphabet)를 탐지하는 딥러닝 프로젝트입니다.
YOLOv8n 기반 **Object Detection**과 **Instance Segmentation** 두 가지 접근법을 비교 실험하였습니다.

## Project Overview

| 항목 | 내용 |
|------|------|
| Task | 의료 X-ray 영상 객체 탐지 (골절, 임플란트, 마커) |
| Model | YOLOv8n (Detection) / YOLOv8n-seg (Segmentation) |
| Dataset | 3-class: Implant, Fracture, Alphabet |
| Epochs | 50 |
| Input Size | 640 x 640 |

## Dataset

- **Implant**: 수술용 금속 고정장치 (나사, 플레이트 등)
- **Fracture**: 골절 부위
- **Alphabet**: X-ray 촬영 시 방향 표시용 알파벳 마커 (L, R 등)

데이터셋은 YOLO 포맷으로 구성되어 있으며, train/val/test split으로 나뉘어 있습니다.

## Results

### Detection vs Segmentation 성능 비교

| Model | Task | mAP50 | Best Epoch |
|-------|------|-------|------------|
| YOLOv8n | Detection (Box) | **0.286** | 22 |
| YOLOv8n-seg | Detection (Box) | **0.592** | 46 |
| YOLOv8n-seg | Segmentation (Mask) | **0.619** | 45 |

### Class별 분석

- **Implant**: 금속 재질 특성상 X-ray에서 높은 contrast를 보여 상대적으로 탐지 성능이 우수
- **Fracture**: 미세 골절선의 낮은 contrast와 다양한 형태 변이로 인해 탐지 난이도가 높음
- **Alphabet**: 단순한 형태로 비교적 안정적인 탐지 가능

### Segmentation 우위 분석

Segmentation 모델이 Detection 대비 Box mAP50 기준 약 **2배 이상** 높은 성능을 기록했습니다.
이는 pixel-level mask 학습 과정에서 객체의 경계와 형태에 대한 더 정밀한 feature를 학습하기 때문으로 분석됩니다.
특히 골절처럼 불규칙한 형태의 객체에서 segmentation의 이점이 두드러집니다.

## Project Structure

```
Bone-Fracture-Detection/
├── README.md
├── .gitignore
├── notebooks/
│   ├── Bone_Fracture_Train.ipynb          # Detection 학습 노트북
│   └── Bone_Fracture_Seg_Train.ipynb      # Segmentation 학습 노트북
├── configs/
│   ├── data.yaml                          # Detection 데이터 설정
│   └── data_seg.yaml                      # Segmentation 데이터 설정
├── runs/
│   └── bone_fracture_v1/                  # Detection 실험 결과
├── runs_seg/
│   └── bone_fracture_seg_v12/             # Segmentation 실험 결과
└── docs/
    └── 결과보고서.pptx                     # 최종 결과 보고서
```

## How to Reproduce

### 1. Environment

- Google Colab (T4 GPU)
- Python 3.10+
- Ultralytics YOLOv8

### 2. Install Dependencies

```bash
pip install ultralytics
```

### 3. Training

**Detection:**
```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(
    data='configs/data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    project='runs',
    name='bone_fracture_v1'
)
```

**Segmentation:**
```python
from ultralytics import YOLO

model = YOLO('yolov8n-seg.pt')
model.train(
    data='configs/data_seg.yaml',
    epochs=50,
    imgsz=640,
    batch=16,
    project='runs_seg',
    name='bone_fracture_seg_v12'
)
```

## Future Improvements

- **Data Augmentation 강화**: Diffusion 기반 synthetic data 생성으로 Fracture 클래스 보강
- **모델 앙상블**: Detection + Segmentation 결과 앙상블을 통한 최종 성능 향상
- **대형 모델 적용**: YOLOv8s/m 등 더 큰 backbone으로 feature extraction 능력 강화
- **Attention 메커니즘**: 미세 골절선에 대한 attention 기반 feature 집중 학습
- **Transfer Learning**: 의료 영상 사전학습 모델 활용

## Tech Stack

- **Framework**: Ultralytics YOLOv8
- **Language**: Python 3.10
- **Training Environment**: Google Colab (NVIDIA T4 GPU)
- **Visualization**: Matplotlib, Ultralytics built-in plots
