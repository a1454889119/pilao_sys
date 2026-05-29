# 基于机器视觉的人体疲劳检测系统运行说明

本文档基于当前项目代码整理。项目主程序是 `main.py`，运行后会启动 PyQt5 图形界面，调用本地 YOLOv5 风格检测模型，通过摄像头实时检测眼睛和嘴部状态，并在判断疲劳时播放提示音。

## 1. 项目功能概述

本项目实现的是一个桌面端疲劳检测系统，核心流程如下：

1. 打开 PyQt5 界面。
2. 加载本地权重文件 `weight_file/eye_close_s.pt`。
3. 调用电脑默认摄像头。
4. 对摄像头画面逐帧进行目标检测。
5. 识别以下 4 类状态：
   - `closed_eye`：闭眼
   - `closed_mouth`：闭嘴
   - `open_eye`：睁眼
   - `open_mouth`：张嘴
6. 每隔约 1 秒统计一段时间内的检测结果。
7. 如果闭眼和张嘴比例达到代码中的疲劳条件，则界面显示疲劳提示，并播放 `music/123.mp3`。

## 2. 项目结构说明

```text
pilao_sys/
├── main.py                 # 主程序入口，启动界面、摄像头和疲劳检测逻辑
├── hubconf.py              # torch.hub.load 使用的本地 YOLOv5 模型入口
├── anniu.py                # PyQt 资源/界面相关生成文件
├── anniu_rc.py             # Qt 资源编译后的 Python 文件
├── anniu.qrc               # Qt 资源配置文件
├── model.py                # Keras 训练脚本，不是当前主程序运行入口
├── ui/
│   └── First.ui            # PyQt5 Designer 生成的界面文件
├── models/                 # YOLOv5 模型结构代码
├── utils/                  # YOLOv5 推理所需工具代码
├── weight_file/
│   ├── eye_close_s.pt      # main.py 默认加载的权重
│   └── eye_close_m.pt      # 另一个可选权重
├── music/
│   └── 123.mp3             # 疲劳报警音频
├── images/                 # 界面背景和按钮图片
└── icons/                  # 图标资源
```

## 3. 主程序代码分析

### 3.1 界面初始化

`main.py` 中的 `MainWindow` 类负责初始化整个窗口。

关键代码位置：

```python
loadUi('./ui/First.ui', self)
self.video = cv2.VideoCapture()
self.video_kaiguan = False
```

含义：

- `loadUi('./ui/First.ui', self)` 加载 Qt Designer 设计好的界面。
- `self.video` 是 OpenCV 摄像头对象。
- `self.video_kaiguan` 是检测开关，`False` 表示未开启检测。

### 3.2 模型加载

当前主程序默认加载：

```python
self.model = torch.hub.load(".", "custom",
                            path='./weight_file/eye_close_s.pt',
                            device='cpu', source='local')
```

说明：

- `source='local'` 表示从当前项目目录加载本地 YOLOv5 代码。
- `"custom"` 对应 `hubconf.py` 中的 `custom()` 函数。
- `path='./weight_file/eye_close_s.pt'` 是默认权重文件路径。
- `device='cpu'` 表示使用 CPU 推理。

如果要改用 `eye_close_m.pt`，可以把路径改成：

```python
path='./weight_file/eye_close_m.pt'
```

### 3.3 按钮绑定

```python
self.qidon_anniu.clicked.connect(self.video_pred)
self.qidon_anniu_2.clicked.connect(self.video_close)
```

界面中有两个主要按钮：

- `qidon_anniu`：启动或停止检测。
- `qidon_anniu_2`：关闭报警音乐。

### 3.4 摄像头检测线程

`Thread` 类负责摄像头读取和模型推理：

```python
window.video.open(0)
ret, frame = window.video.read()
frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
results = window.model(frame)
image = results.render()[0]
```

说明：

- `window.video.open(0)` 打开默认摄像头。
- `cv2.cvtColor` 将 OpenCV 默认的 BGR 图像转为 RGB。
- `window.model(frame)` 对当前帧进行推理。
- `results.render()[0]` 将检测框绘制到图像上，用于界面显示。

检测结果会被转换成类别名并保存到 `window.duilie`：

```python
self.class1 = {0:"closed_eye", 1:"closed_mouth", 2:"open_eye", 3:"open_mouth"}
```

### 3.5 疲劳判断线程

`Thread10` 类每隔约 1 秒统计一次 `window.duilie` 中的检测结果。

代码中的疲劳判断条件是：

```python
if sum <= 2 * closed_eye and sum <= open_mouth * 4:
```

等价理解：

- 闭眼数量至少占检测总数的约一半。
- 张嘴数量至少占检测总数的约四分之一。

满足条件时：

```python
window.aboutLabel_2.setText('发现疲劳!')
pygame.mixer.music.load('.//music//123.mp3')
pygame.mixer.music.play()
```

程序会在界面中显示疲劳状态，并播放报警音乐。

## 4. 权重文件

权重文件下载地址：

<https://drive.google.com/drive/folders/1fYoBNWX8xrCYKRJLfyrbeQbfwY4tb6kn?usp=drive_link>

下载后请放到项目的 `weight_file/` 目录下。

主程序默认要求存在：

```text
weight_file/eye_close_s.pt
```

当前代码中也已有可选权重：

```text
weight_file/eye_close_m.pt
```

## 5. 环境准备

建议使用 Python 3.8、3.9 或 3.10。由于 PyTorch、PyQt5、OpenCV 这类库对 Python 版本和系统环境比较敏感，不建议优先使用过新的 Python 版本。

### 5.1 创建虚拟环境

使用 Conda：

```bash
conda create -n pilao_sys python=3.9
conda activate pilao_sys
```

或使用 venv：

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 5.2 安装依赖

CPU 版本 PyTorch 可参考下面命令：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

再安装项目运行需要的其他库：

```bash
pip install pyqt5 opencv-python pygame pandas numpy pillow pyyaml requests tqdm matplotlib seaborn psutil
```

如果使用 NVIDIA GPU，请根据自己的 CUDA 版本到 PyTorch 官网选择对应安装命令。

## 6. 运行方法

进入项目根目录：

```bash
cd d:\学习\Pycharm\毕业设计\pilao_sys
```

启动主程序：

```bash
python main.py
```

运行后操作方式：

1. 点击界面中的启动按钮，程序会打开默认摄像头并开始检测。
2. 检测过程中，摄像头画面会显示在界面中央。
3. 如果程序判断为疲劳状态，会显示疲劳提示并播放报警音乐。
4. 点击关闭音乐按钮可以停止报警音。
5. 再次点击启动按钮可以关闭检测。

## 7. 运行前检查清单

运行前请确认：

- 摄像头可用，且没有被其他软件占用。
- `weight_file/eye_close_s.pt` 存在。
- `music/123.mp3` 存在。
- `ui/First.ui` 存在。
- `anniu_rc.py` 存在。
- 当前终端路径是项目根目录。
- PyTorch 能正常导入。

可以先执行：

```bash
python -c "import torch; print(torch.__version__)"
python -m py_compile main.py
```

## 8. 常见问题

### 8.1 PyTorch 动态库加载失败

如果出现类似错误：

```text
OSError: [WinError 1114] 动态链接库(DLL)初始化例程失败
```

通常是 PyTorch 安装包、Python 版本、显卡驱动或 CUDA 环境不匹配导致。建议：

- 新建 Python 3.9 虚拟环境。
- 先安装 CPU 版本 PyTorch 验证能否运行。
- 如果需要 GPU，再安装与 CUDA 版本匹配的 PyTorch。

### 8.2 摄像头打不开

代码默认打开 0 号摄像头：

```python
window.video.open(0)
```

如果电脑有多个摄像头，可以尝试改成：

```python
window.video.open(1)
```

### 8.3 界面中文显示乱码

当前 `main.py` 和 `ui/First.ui` 中部分中文字符串已经出现乱码，但不影响主要运行逻辑。若需要修复显示文字，可以重新用 UTF-8 编码保存源文件和 UI 文件，或在 Qt Designer 中重新设置界面文字。

### 8.4 权重路径错误

如果提示找不到权重文件，请确认文件路径和文件名与代码一致：

```text
./weight_file/eye_close_s.pt
```

路径是相对项目根目录的，因此必须在项目根目录执行 `python main.py`。

### 8.5 `model.py` 运行报错

`model.py` 是一个 Keras 训练脚本，不是当前系统主入口。主程序是 `main.py`。运行疲劳检测系统时不需要执行 `model.py`。

## 9. 代码中值得注意的地方

当前代码可以作为毕业设计演示系统使用，但如果继续完善，建议关注以下几点：

- PyQt 子线程中直接修改界面控件，严格来说不符合 Qt 推荐做法，后续可以改成 `pyqtSignal` 通知主线程更新 UI。
- 检测开关、摄像头读取和音乐播放都依赖全局变量 `window`，后续可以封装到 `MainWindow` 内部，降低耦合。
- 疲劳判断阈值写死在 `Thread10` 中，后续可以做成界面参数或配置文件。
- 模型路径写死为 `eye_close_s.pt`，后续可以增加权重选择功能。
- UI 和源码中的中文文本存在编码乱码，建议统一改为 UTF-8。

## 10. 本次验证情况

已验证：

```bash
python -m py_compile main.py
```

结果：`main.py` 语法检查通过。

未完整验证图形界面运行和模型推理，因为当前测试环境中 `torch` 加载动态库时报错。目标电脑上只要 PyTorch 环境正常、摄像头可用、权重文件路径正确，即可按上面的步骤运行。
