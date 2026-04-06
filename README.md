从零开始搭建环境 训练水稻成熟度检测数据集的模型 如何使用YOLOv8训练水稻穗成熟度数据集 检测水稻成熟状态中的稻花 稻谷未成熟 稻谷成熟
@[toc]

**数据集描述：**

**水稻穗成熟度数据集 3类， 
Rice flowers --稻花
unripe --稻谷未成熟
ripe --稻谷成熟 
5230张。数据集按7：2：1分配。其中 训练集3626张图片，测试集1084张，验证集520张图片。 
数据包含原始图片，xml，和yolo的txt格式。**

水稻穗成熟度检测数据集，包 3 类（稻花、未成熟稻谷、成熟稻谷），共 5230 张图像，使用 **YOLOv8** 进行目标检测训练和推理。 **从零开始搭建环境、训练模型、推理和评估的完整指南**，适用于水稻穗成熟度检测任务。

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b4d025aad6724761867d31d4f9d30e63.png)

## 🧰 一、环境搭建

### 1. 安装 CUDA 驱动

确保你的 NVIDIA 显卡驱动支持 CUDA。你可以通过以下命令查看驱动版本：

```bash
nvidia-smi
```

安装对应版本的 CUDA Toolkit（如 CUDA 11.8）：

- 官网：https://developer.nvidia.com/cuda-downloads

---

### 2. 安装 Anaconda

下载并安装 Anaconda（推荐使用 Miniconda）：

- 官网：https://docs.conda.io/en/latest/miniconda.html

创建虚拟环境：

```bash
conda create -n rice_detection python=3.9
conda activate rice_detection
```

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f8960a7d73604049878f323b0473b8bf.png)

### 3. 安装依赖项

```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python matplotlib numpy
```

---

## 📁 二、数据集结构与准备

### 1. 数据集目录结构（YOLO 格式）

假设![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8218af09694a4e3bb632ce775a4f11cb.png)
假设你的数据集应组织为如下结构：

```
rice_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

### 2. `data.yaml` 文件内容

```yaml
train: ./rice_dataset/images/train
val: ./rice_dataset/images/val
test: ./rice_dataset/images/test

nc: 3
names: ['rice_flower', 'unripe', 'ripe']
```

---

## 🏋️‍♂️ 三、调用 YOLOv8 进行训练

### 1. 下载 YOLOv8 官方预训练模型

```bash
# 下载 YOLOv8s 预训练权重
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
```

### 2. 开始训练

```python
from ultralytics import YOLO

# 加载预训练模型
model = YOLO('yolov8s.pt')

# 开始训练
results = model.train(
    data='rice_dataset/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    project='rice_detection',
    name='yolov8s_rice',
    save=True,
    save_period=5,
    pretrained=True,
    cache=True,
    optimizer='AdamW',
    lr0=0.001,
    lrf=0.01,
    cos_lr=True,
    augment=True,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=0,
    translate=0.1,
    scale=0.5,
    shear=0,
    perspective=0.0001,
    flipud=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.2
)
```

或使用命令行方式训练：

```bash
yolo train data=rice_dataset/data.yaml model=yolov8s.pt epochs=100 imgsz=640 batch=16 device=0
```

---

## 🔍 四、推理代码（单张图像 / 视频 / 摄像头）

### 1. 使用训练好的模型进行推理

```python
from ultralytics import YOLO
import cv2

# 加载训练好的模型
model = YOLO('runs/detect/yolov8s_rice/weights/best.pt')

# 单张图像推理
results = model('test_images/rice_1.jpg')

# 可视化结果
for r in results:
    im = r.plot()
    cv2.imshow('Detection', im)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
```

### 2. 实时摄像头检测

```python
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    for r in results:
        annotated_frame = r.plot()
        cv2.imshow('YOLOv8 Detection', annotated_frame)

    if cv2.waitKey(1) == 27:  # Press ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
```

---

## 📊 五、评估模型性能

```python
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/detect/yolov8s_rice/weights/best.pt')

# 在验证集上评估
metrics = model.val(data='rice_dataset/data.yaml')

# 输出指标
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.precision)
print("Recall:", metrics.box.recall)
```

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b9a9f6bbe1ab4e05b38cc675b7f9c232.png)


## 📦 六、结果保存（图像、视频、JSON）

### 1. 保存检测图像

```python
results = model('test_images/rice_1.jpg')
for r in results:
    im = r.plot()
    cv2.imwrite('output/rice_1_result.jpg', im)
```

### 2. 保存视频检测结果

```python
cap = cv2.VideoCapture('test_videos/rice_video.mp4')
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output/rice_result.mp4', fourcc, fps, (w, h))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame)
    for r in results:
        annotated_frame = r.plot()
        out.write(annotated_frame)
        cv2.imshow('Detection', annotated_frame)
        if cv2.waitKey(1) == 27:
            break

cap.release()
out.release()
cv2.destroyAllWindows()
```

### 3. 保存检测结果为 JSON 文件

```python
import json

def save_detection_json(results, filename):
    detection_list = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls)
            conf = float(box.conf)
            xyxy = box.xyxy.tolist()
            detection_list.append({
                "class_id": cls,
                "class_name": model.names[cls],
                "confidence": conf,
                "bbox": xyxy
            })
    with open(filename, 'w') as f:
        json.dump(detection_list, f, indent=4)

# 使用示例
results = model('test_images/rice_1.jpg')
save_detection_json(results, 'output/rice_result.json')
```

--
---

## 📌：mAP 达到 85.9 的建议

- 使用 `yolov8s` 或 `yolov8m` 模型
- 使用 `imgsz=640` 训练分辨率
- 启用数据增强（Mosaic、Mixup）
- 使用 `cos_lr` 学习率调度
- 使用 `AdamW` 优化器
- 设置合理 `batch size`（16~32）
- 使用 `cache=True` 加快训练速度
- 多尺度训练（`multi_scale=True`）

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bc9db86b82644b4e8bd787863839b5dd.png)
以上文字及代码仅供参考学习使用。
