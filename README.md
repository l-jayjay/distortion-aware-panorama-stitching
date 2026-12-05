# 宽视角全景拼接

本项目比较平面单应性和柱面投影在宽视角全景中的边缘拉伸，并可运行课程 LAB 002 作为原版对照。[实验方法](docs/direction_01_method.md) · [实拍结果](docs/direction_01_results.md)

## 安装

需要 Python 3.11 或 3.12。从克隆后的仓库根目录运行以下命令。使用 Python 3.11 时，把第一行的解释器换成 `python3.11`。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell 下可用 `py -3.12 -m venv .venv` 创建环境，再运行 `.venv\Scripts\Activate.ps1` 和 `python -m pip install -r requirements.txt`。

## 使用自己的照片

将至少三张连续拍摄、相邻画面有重叠的 JPG 或 JPEG 放入 `pic/`。建议整组使用同一镜头和倍率。按拍摄次序为照片命名，如 `01.jpg`、`02.jpg`、`03.jpg`。程序优先使用 EXIF 拍摄时间，并用文件名自然排序处理时间缺失或相同的情况。

**只需准备照片并指定 `--mode cylindrical`。** 相机型号、焦距、主点和配置文件均可省略。例如，下面的命令取序列中间三张照片，自动选择像素焦距。

```sh
python main.py --mode cylindrical --group A
```

照片在其他目录时，用 `--input "我的照片"` 指定位置。A、B、C、D、E 组分别使用 3、5、9、13、17 张照片。省略 `--group` 时会运行当前输入能组成的组。`--center` 可指定中心照片，编号从 1 开始，默认使用序列中间的照片。`--mode analyze` 可生成缩略图和排序清单供检查，`--mode planar` 可单独运行平面拼接。

默认的输入目录、配置和输出目录按仓库根目录解析。显式传入的相对路径以当前终端目录为起点。路径包含空格时请加引号。完整选项见 `python main.py --help`。

### 如何提供焦距

柱面投影需要一个以像素为单位的焦距。选以下一种用法即可。

**已知当前处理分辨率的像素焦距（px）**

用 `--focal` 直接指定，柱面拼接会跳过焦距搜索。下面的 `1000` 只是示例，请换成你的值。

```sh
python main.py --mode cylindrical --group A --resolution debug --focal 1000
```

默认的 `debug` 最长边为 1428 px，`standard` 为 2856 px，`full` 使用原尺寸。若标定得到的是原尺寸下的像素焦距，按图像实际等比缩放比例换算。例如宽高都缩到一半，像素焦距也减半。若已知主点，可用 `--principal CX CY` 提供同一处理分辨率下的坐标，默认采用图像中心。

如果已有镜头实际焦距和与工作图宽度方向对应的有效感光宽度，两者均以 mm 计，可用「实际焦距 × 工作图宽度 ÷ 有效感光宽度」换算为 px 再传给 `--focal`。

**不知道焦距**

直接运行上面的快速开始命令。如果整批 JPG 的 EXIF 都记录了一致的 35 mm 等效焦距，程序会自动换算为像素初值。其他情况下按默认的 58° 水平视场生成初值。程序在初值的 0.7–1.3 倍内搜索，并根据相邻照片的匹配点对齐误差选择工作焦距。搜索使用所有输入照片的相邻图对，`--group` 决定最终拼接哪些照片。结果目录中的 `focal_search/initial_camera.json` 记录初值来源，`focal_search/selected.json` 记录实际选中的值。

## 运行 LAB 002 对照

从课程仓库取得 LAB 002 源码。通过 `--teacher` 指向包含 `python/panorama_stitch/` 的 `lab-002` 目录，也可以设置环境变量 `PANORAMA_LAB002`。如果已将课程仓库放在本项目旁边且目录名为 `Vision-Hu13`，程序会自动找到它。[课程仓库](https://github.com/hub-fover/Vision-Hu13)

以下示例把课程源码克隆到本仓库旁边，再运行五张照片的三路对照。请按本机实际位置调整 `--teacher` 参数。

```sh
git clone https://github.com/hub-fover/Vision-Hu13.git ../Vision-Hu13
python main.py --mode compare --group B --teacher "../Vision-Hu13/lab-002"
```

`baseline` 仅运行课程原版，`compare` 生成原版、平面和柱面对照，`all` 还包含输入分析及 standard 复验。单独运行 `analyze`、`planar`、`cylindrical`、`focal-search` 或 `failure-analysis` 只需本项目的 Python 依赖。

## 结果与复现

程序会打印本次输出目录。默认位置为 `results/direction_01/`，同一输出位置已有运行记录时，新结果进入其 `runs/` 子目录。也可以用 `--output` 指定位置。拼接图和掩膜按方法、分辨率和组别存放。`comparisons/` 保存并排图和局部尺度，`metrics/` 保存统计表，`failure_cases/` 保存失败诊断。

要复现报告中的五组实验，将附件中的 33 张照片按原文件名放入 `pic/`，并准备 LAB 002 源码。

```sh
python main.py --mode all --teacher "../Vision-Hu13/lab-002"
```

## 运行测试

```sh
python -I -m pytest --disable-plugin-autoload -q
```

程序可找到 LAB 002 时，测试还会包含一项原版对照检查。
