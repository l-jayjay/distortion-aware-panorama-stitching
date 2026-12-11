# 宽视角全景拼接

用同一组手持旋转拍摄的照片做平面拼接和柱面拼接，观察全景边缘的物体被横向拉宽了多少。也可以运行课程 LAB 002，用它的结果作对照。

## 用自己的照片拼接

在项目根目录用 Python 3.11 或 3.12 创建虚拟环境并安装依赖。以下示例使用 Python 3.12。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell 可用 `py -3.12 -m venv .venv` 创建环境，再用 `.venv\Scripts\Activate.ps1` 激活。

把至少三张相邻画面有重叠的 JPG 放进 `pic/`，尽量使用同一镜头和倍率。程序优先按 EXIF 拍摄时间排序，时间相同或缺失时参考文件名。用 `01.jpg`、`02.jpg` 这样的名字保留拍摄顺序。

```sh
python main.py --mode cylindrical --group A
```

这条命令取序列中间三张照片，自动选择焦距。照片在其他目录时加 `--input "照片目录"`。A 到 E 组依次取 3、5、9、13、17 张，省略 `--group` 会运行能组成的各组。`--center` 可指定中心照片，编号从 1 开始。要核对输入顺序，运行 `python main.py --mode analyze`，查看输出中的 `data_analysis/contact_sheet.jpg` 和 `data_analysis/image_order.csv`。

**焦距可以省略。** 柱面投影使用像素焦距。若整组 JPG 都有相同的 EXIF 35 mm 等效焦距，程序按图像对角线换算初值。否则按 58° 水平视场估算。程序比较初值的 0.7、0.85、1、1.15、1.3 倍，用相邻照片中未参与拟合的匹配点计算对齐误差，再选取工作焦距。搜索使用整个输入序列，结果保存在 `focal_search/selected.json`。

已知像素焦距时，用 `--focal` 直接指定即可跳过搜索。默认 `debug` 的最长边为 1428 px，`--resolution standard` 为 2856 px，`full` 使用原尺寸。例如，处理后焦距为 1000 px 时加 `--focal 1000`。焦距和可选的主点 `--principal CX CY` 都按处理后的尺寸填写。若图像缩小一半，像素焦距也减半。只有镜头实际焦距（mm）时，还需要与图像宽度对应的有效感光宽度（mm）。像素焦距 = 实际焦距 × 处理后图宽 ÷ 有效感光宽度。

## 复现报告与查看结果

将报告使用的 33 张原图按原文件名放入 `pic/`。下面假设课程仓库与本项目位于同一目录。其他位置可通过 `--teacher` 或环境变量 `PANORAMA_LAB002` 指定。[LAB 002 源码](https://github.com/hub-fover/Vision-Hu13)

```sh
python main.py --mode all --teacher "../Vision-Hu13/lab-002"
```

`all` 会运行输入分析、焦距搜索和五组对照，并用 standard 分辨率重跑 B 组。只比较五张照片可用 `--mode compare --group B`。单独运行 `planar`、`cylindrical`、`focal-search` 或 `failure-analysis` 只需本项目。`baseline`、`compare` 和 `all` 需要 LAB 002。

默认输出到 `results/direction_01/`，重复运行时新结果放入其 `runs/` 子目录。终端会显示本次路径，也可用 `--output` 指定目录。

| 想看什么                       | 本次输出目录中的位置                                                 |
| ------------------------------ | -------------------------------------------------------------------- |
| 拼接图                         | `{baseline,planar,cylindrical}/debug/组名/panorama.jpg`            |
| 五组对照、同一工作台的局部拉伸 | `comparisons/groups.jpg`、`comparisons/edge_B/same_scale.jpg`    |
| 匹配、内点和各组结果           | `metrics/pairwise_metrics.csv`、`metrics/experiment_summary.csv` |
| 失败原因和对齐预览             | `failure_cases/`                                                   |

默认参数见 `configs/direction_01.json`。用 `python main.py --help` 查看选项，用 `python -I -m pytest -q` 运行测试。已配置 LAB 002 时，测试也会核对原版拼接输出。
