# CUB 鸟类识别基础项目

所有文件、运行环境、下载缓存、数据和模型保存在本目录。已有 pro_proposal.docx 保留不变。

## 单张照片预测

`predict.py` 直接接收完整照片，使用验证集选出的整图模型，返回排名前五的鸟种和分数。提供 `--bbox` 时会自动使用上一轮的 ViT-B/14 鸟框模型。坐标为原图左上角 x、y 和宽、高，单位为像素。

    .\.venv\Scripts\python.exe predict.py "bird.jpg"
    .\.venv\Scripts\python.exe predict.py "bird.jpg" --bbox 50 40 160 120

## 同一张照片里有多只鸟

在项目目录运行下面的命令。程序会自动找鸟，给每只鸟编号，并在 CUB 的 200 个鸟种中逐只分类。识别为同种的个体也会分别计数。

    .\.venv\Scripts\python.exe predict.py "合照.jpg" --multi --annotated "标注.png" --output "结果.json"

`--annotated` 和 `--output` 都可省略。终端会输出 JSON，`bird_count` 是检出的个体总数，`species_counts` 按每只鸟的首选鸟种计数。每个个体都有编号、位置、检测分数和五个候选鸟种。框坐标为按 EXIF 方向摆正后的照片像素，依次为左上角 x、y、宽、高，与标注图一致。未检出鸟时，个体列表为空，计数为 0。

定位采用 COCO 预训练的 Faster R-CNN ResNet-50 FPN V2，逐框分类采用项目验证集选出的 DINOv2 ViT-B/14 鸟框模型，复用训练时的边距和 Letterbox。首次使用会下载约 167 MiB 检测权重到项目的 Torch 缓存，之后可离线使用。[检测器说明](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)

`--detection-threshold` 默认为 0.5，调低可保留更多候选框，调高可减少误检。检测分数来自定位模型，鸟种分数是分类器在 200 个候选中的相对分数。很小、被遮挡或重叠的个体可能漏检。项目报告的 90.83% 是整图单标签分类的官方测试 Top-1，多鸟场景的整体准确率还需要逐只标注的数据来评估。

项目自带的验证照片里有一只海鸥和一只鸬鹚，可以直接试跑。

    .\.venv\Scripts\python.exe predict.py "data/CUB_200_2011/images/024.Red_faced_Cormorant/Red_Faced_Cormorant_0009_796314.jpg" --multi --annotated "runs/multi_bird_demo/cormorant_and_gull.png" --output "runs/multi_bird_demo/cormorant_and_gull.json"

## 无鸟框整图优化 · DINOv2 ViT-L/14

本轮沿用原来的 4,794 张训练图、1,200 张验证图与 5,794 张官方测试图。三个训练种子为 42、43、44。训练、验证和预测只使用整张照片，实验脚本通过图片编号校验划分，读取图片路径与类别标签，跳过鸟框文件。

**官方测试集 Top-1 从上一轮整图模型的 88.78% 提升到 90.83%，增加 2.05 个百分点。** 每个种子都超过了 90% 所需的 5,215 张正确预测。下表的均值和样本标准差按三个独立种子的测试成绩计算。

| 训练种子 | 上轮整图 Top-1 | 本轮答对 / 5,794 | 本轮 Top-1 | 本轮 Top-5 | 本轮 Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 88.76% | 5,266 | 90.89% | 98.41% | 90.78% |
| 43 | 88.83% | 5,265 | 90.87% | 98.41% | 90.75% |
| 44 | 88.75% | 5,257 | 90.73% | 98.38% | 90.62% |
| 均值 ± 样本标准差 | 88.78% ± 0.05% | — | **90.83% ± 0.09%** | **98.40% ± 0.02%** | **90.72% ± 0.09%** |

与上一轮逐图配对后，三个种子分别多认对 123、118、115 张。Top-5 和 Macro-F1 的三种子均值分别增加 0.18 和 1.87 个百分点。[逐种子对比](results/full_image_vitl14/comparison.csv) · [均值、标准差与提升幅度](results/full_image_vitl14/summary.csv)

本轮在同一块 RTX 5070 上复测单张照片的 GPU 前向时间。模型和输入预先载入显存，预热 10 次后取 50 次的中位数。上一轮 ViT-B/14 单视图为 9.37 ms，本轮 ViT-L/14 双视图为 93.24 ms。计时覆盖编码器与分类器，图片解码、缩放和首次加载权重的时间另计。

验证集选中的模型共享冻结的 ViT-L/14 编码器。训练时每张照片生成两份 518×518 输入，一份等比例缩放并填边（Letterbox），另一份将整张照片缩放至正方形后水平翻转。推理时使用两份 672×672 Letterbox 输入，分别为原图和镜像。分类特征由最后四层的全局标记和末层图像块的均值拼接而成。

每个种子单独训练一个线性分类器。核岭回归分类器使用 4,794 张训练图的平均视图特征和类别标签，三个种子共用。对余弦相似度 s，核函数取 s + s²，正则化系数为 0.2。每个分类器先对同一张图的两份视图取平均分，再将两组类别分数调整到相同尺度后等权合并。每个种子各自产生完整的测试预测。

脚本在验证集上比较了 24 套训练视图、推理视图和分类器组合，包含局部注意力分类器及训练时加入 672 像素视图的对照。按三个种子的验证 Top-1 均值选方案，再按验证成绩选默认模型。种子 42、43、44 分别在第 24、23、13 轮选出线性分类器，最终组合各判对 1,104、1,102、1,102 张，平均 91.89%。默认单图预测使用种子 42。三个种子的模型文件均在本轮官方测试前记录了 SHA-256。上一轮报告中已有同一官方测试集的成绩。[验证候选](results/full_image_vitl14/validation_candidates.csv) · [选模记录与校验值](results/full_image_vitl14/selection.json)

另在验证集上试过将上一轮 ViT-B/14 的分数加入组合，以及将局部图像块的二阶统计加入核函数。两项探索的最高三种子验证 Top-1 均值分别为 91.81% 和 91.36%。

双击 `Run_Full_Image.bat` 可完成特征提取、三个种子的训练、验证选模、官方测试和制表。已有实验会复用已校验的特征与模型。下方命令可在独立目录从头复现。首次运行需下载约 1.22 GB 的官方 ViT-L/14 权重，训练和评估需要 CUDA。每个种子的逐图预测、混淆矩阵和模型保存在对应的 `runs/实验名/seed种子/` 目录。

    .\Run_Full_Image.bat --run runs/full_image_repeat --results results/full_image_repeat

## 上一轮 ViT-B/14 与 ResNet-18 对照

两个模型都在同一批 5,794 张官方测试图上评估。下表为训练种子 42、43、44 的均值 ± 样本标准差，提升按未舍入的同种子成绩配对计算。鸟框组在推理时使用真实位置标注。

| 输入 | ResNet-18 Top-1 | DINOv2 Top-1 | Top-1 提升（百分点） | DINOv2 Top-5 | DINOv2 Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 整图 | 65.56% ± 0.62% | 88.78% ± 0.05% | +23.23 | 98.22% ± 0.05% | 88.85% ± 0.07% |
| 鸟框 | 75.79% ± 0.18% | 89.66% ± 0.02% | +13.86 | 98.11% ± 0.03% | 89.71% ± 0.02% |

ViT-B/14 使用 392×392 Letterbox 输入。分类器在 4,794 张训练图的原图和水平翻转视图上训练 32 轮，验证和测试均使用单视图。我们比较了最后一层的全图特征，以及最后四层的全图特征拼接末层图像块的平均特征。先为每个种子选择验证 Top-1 最高的轮次，再按三个种子的验证均值选特征。两种输入都选中多层特征，整图和鸟框验证 Top-1 分别为 90.33% 和 90.56%。这一轮的整图和鸟框部署模型均来自种子 44。三个种子共享同一个冻结的编码器。[验证候选](results/dinov2_letterbox/validation_candidates.csv) · [逐种子对照](results/dinov2_letterbox/comparison.csv) · [指标汇总](results/dinov2_letterbox/summary.csv)

在鸟框验证集上，Brandt Cormorant 与 Pelagic Cormorant 的相互误判由 15 次降至 4 次。两个类别各有 6 张验证图，每张图在三个种子上各计一次。计算成本也有增加。在本机 RTX 5070 上将模型和图像预载入 GPU，预热 10 次后取 50 次单图前向中位数，ResNet-18 为 1.51 ms，DINOv2 为 10.95 ms。

这组结果比较了完整迁移学习方案，预训练模型、训练方法和输入分辨率均有变化。DINOv2 作者在构建预训练数据时使用 CUB 官方训练集作为图像检索参考，并对评估集的近重复图像做了过滤。本项目的 1,200 张验证图来自该官方训练集。[DINOv2 论文，第 3 节和表 15](https://arxiv.org/html/2304.07193)

双击 `Run_DINOv2.bat` 可训练并生成对比表。已有实验会复用验证集选定的模型和缓存特征。如需在独立目录从头提取特征和训练分类器，可运行下方命令。首次运行需要下载固定版本的官方代码和约 346 MB 的预训练权重，项目会校验权重的 SHA-256。[固定版本模型代码](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8)

    .\Run_DINOv2.bat --run runs/dinov2_repeat --results results/dinov2_repeat

## ResNet-18 基线运行方法

重新完整训练：双击 Start_Training.bat。若 baseline_full 已存在，会创建带时间戳的新实验目录，不覆盖已有结果。继续最近一次基础训练：双击 Resume_Training.bat。训练已完成 10 轮时，继续操作不会额外增加轮数；如需延长训练，请用 --resume --epochs 20。

PowerShell 命令（在本目录执行）：

    .\.venv\Scripts\python.exe train.py --run runs/baseline_full
    .\.venv\Scripts\python.exe train.py --resume --run runs/baseline_full
    .\.venv\Scripts\python.exe train.py --crop --margin 0.1 --run runs/crop_margin010

仅在最终方法确定后评估官方测试集：

    .\.venv\Scripts\python.exe train.py --evaluate --run runs/baseline_full

训练默认 10 epochs，前 2 轮冻结主干、只训练分类层，其后微调全部参数。ResNet-18 ImageNet 预训练；输入 224×224；batch size 32；AdamW；主干学习率 0.0001，分类层 0.001；混合精度。显存不足可用 --batch-size 16，数据加载遇到问题可用 --workers 0。Ctrl+C 停止后，可以从最后一个完整 epoch 继续。继续训练不保证与不中断运行逐步一致，因为数据加载器随机状态会重置。

## 数据与评估

官方训练集 5994 张按类别划分为 4794 张训练、1200 张验证，随机种子 42；官方测试集 5794 张留作最终评估。splits.json 保存实际图片 ID，environment.json 保存划分哈希与环境信息。整图和裁剪实验使用同一划分。裁剪依赖真实边界框，属于额外标注条件，不能宣称是无需定位标注的自动识别改进。--margin 0.1 表示边界框的每一侧扩展原宽/高的 10%。训练与验证增强不同，但两个实验的增强规则相同。

数据集官方 MD5: 97eceeb196236b17998738112f37df78。prepare_data.py 校验压缩包、解压并逐张验证 11788 张图片。

## 输出

runs/实验名/ 中：config.json 参数；environment.json 环境和划分；splits.json 图片划分；history.csv 每轮 loss、Top-1、Top-5、Macro-F1 和时间；learning_curves.png 曲线；best.pt 验证准确率最佳模型；last.pt 用于断点继续；completed.json 训练完成记录。显式测试后另外生成 test_metrics.json、test_confusion_matrix.csv、test_predictions.csv。分类编号为 0 到 199。

smoke 实验只使用极少量图片检查流程，其指标不能作为正式项目结果。

## 来源与限制

数据：https://www.vision.caltech.edu/datasets/cub_200_2011/
下载：https://data.caltech.edu/records/65de6-vp158
引用：Wah, Branson, Welinder, Perona, Belongie. The Caltech-UCSD Birds-200-2011 Dataset. CNS-TR-2011-001, 2011.
模型：https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html
ResNet：He et al., Deep Residual Learning for Image Recognition, CVPR 2016.
迁移学习参考：https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html

数据限非商业研究和教育使用。CUB 官方指出与 ImageNet 可能存在图片重叠，报告必须说明预训练数据重叠限制。不要将其他数据集和 CUB 随意混合。模型文件仅在本地保存；按课程要求不要把 checkpoint 放入最终补充材料。项目脚本由 Codex 生成，请按课程 AI 使用政策披露并自行理解、核验。

## 本机已验证结果（2026-11-03）

Python 3.14.6；PyTorch 2.11.0+cu128；torchvision 0.26.0+cu128；CUDA 12.8；RTX 5070 12GB。已验证 sm_120 支持、真实 GPU 前向/反向计算、依赖完整性、断点继续、裁剪训练和单图预测。

200 类整图正式基准已完成 10 轮，最佳为第 10 轮：验证集 Top-1 71.50%，Top-5 91.67%，Macro-F1 0.7093。官方测试集未进行指标评估。结果来自单个随机种子，属于初步基准。训练准确率约 99.81%，高于验证准确率，后续可以用增强、正则化和裁剪对照研究泛化。

最佳模型：runs/baseline_full/best.pt
结果摘要：runs/baseline_full/validation_summary.json
曲线：runs/baseline_full/learning_curves.png
逐轮结果：runs/baseline_full/history.csv
首次正式训练日志：runs/baseline_train.log
数据样例图：data/dataset_preview.png
数据完整性：data/verification.json
硬件验证：gpu_check.json
预测示例：runs/baseline_full/prediction_example.json

以下命令使用首次正式训练的 ResNet-18 整图模型识别自己的图片。

    .\.venv\Scripts\python.exe predict.py "你的图片完整路径.jpg" --checkpoint runs/baseline_full/best.pt

模型输出的 score 为 softmax 分数，未做概率校准。项目只识别训练中定义的 200 个类别。

也可以显式使用 ResNet-18 的 Letterbox 模型。以下命令选择各自验证集 Top-1 最高的 checkpoint，整图为种子 44，鸟框为种子 43。

    .\.venv\Scripts\python.exe predict.py "bird.jpg" --checkpoint runs/full_letterbox_seed44/best.pt
    .\.venv\Scripts\python.exe predict.py "bird.jpg" --checkpoint runs/letterbox_seed43/best.pt --bbox 50 40 160 120

`--bbox` 指原始图片上的鸟框，按左上角 x、左上角 y、宽、高输入像素坐标。示例中的坐标需换成实际鸟框。脚本按 checkpoint 中的边距扩展鸟框，再使用对应模型在验证时的预处理。用 `--output prediction.json` 可同时保存 Top-5 结果。

主下载来源为 CaltechDATA。由于连接缓慢，实际图片包使用 https://media.githubusercontent.com/media/vignagajan/CUB-200-2011/main/CUB_200_2011.tgz 镜像下载；其 MD5 与官方完全一致，并已逐张验证全部图片。download_files.py 支持分段与续传；prepare_data.py 负责最终校验。镜像模式先生成 data/CUB_mirror.tgz，校验解压前需要将其改名为 data/CUB_200_2011.tgz；本次已完成这些步骤，无需重复下载。

## 整图与裁剪配对实验

双击 Run_Comparison.bat 可运行/继续实验。已经完成的训练会跳过，最后重新验证并生成分析；不要在已有对照训练尚未结束时重复启动。

设计：训练随机种子 42、43、44，每个种子分别训练整图和鸟区域裁剪模型；数据划分统一固定 split-seed=42。训练 10 轮，前 2 轮冻结主干，其他设置一致。裁剪边界框的每一侧扩展原宽/高的 10%。首次整图 seed42 使用 runs/baseline_full，crop42 使用 runs/crop_margin010，其余目录为 runs/comparison_模式_seed种子。

train.py 现在将 --seed（训练随机性）与 --split-seed（数据划分，默认42）分开；兼容原先未记录 split_seed 的 checkpoint。旧模型和原始结果没有改动。

compare_experiments.py 会检查 6 个实验的数据划分哈希、验证图片 ID 和受控参数一致，重新加载每次验证 Top-1 最佳模型，仅在同一验证集上评估。结果保存在 runs/comparison：

- comparison_report.txt：中文实验报告与限制。
- summary.json / validation_results.csv：汇总与逐次指标。
- paired_differences.csv：每组提升幅度、纠正和新增错误数量。
- bird_size_analysis.csv：边界框占图比例分组比较。
- per_class_results.csv：类别级结果（每类仅6张验证图片，需谨慎解释）。
- validation_predictions.csv：可复核的逐图预测。
- performance_comparison.png：三次训练均值与样本标准差。
- validation_curves.png：训练过程中的验证准确率。
- bird_size_comparison.png：不同目标大小下的表现。
- qualitative_examples.png：种子42的改善与退步案例，按结果选择，用于解释。

误差条和阴影代表训练种子间样本标准差，不是置信区间。裁剪依赖额外真实位置标注，并同时改变目标尺度和背景，因此不能单凭结果推断背景的因果作用。官方测试集继续留作最终评估。

本次配对实验结果（2026-11-03）：整图 Top-1 70.31% ± 1.13%，裁剪 67.44% ± 0.05%（3 个训练种子的均值 ± 样本标准差）。整图平均高 2.86 个百分点；三个种子方向一致。边界框占图不足 10% 的 33 张图片中，裁剪平均高 14.14 个百分点，属于小样本探索结果。官方测试集未评估。

案例复核提示，Resize(256)+CenterCrop(224) 对狭长鸟区域可能截去头、尾。后续可以单独比较等比例缩放和填充方式；本次裁剪结果不能视为对所有裁剪方法的结论，也不能单独判断背景作用。

## 完整鸟区域的等比例缩放填充实验

运行 Run_Letterbox.bat（训练进行中不要重复启动）。新结果保存在 runs/letterbox_seed42、letterbox_seed43、letterbox_seed44；三方案对比保存在 runs/letterbox_comparison。旧整图和中心裁剪模型及结果保持不变。

新命令示例：

    .\.venv\Scripts\python.exe train.py --crop --resize-mode letterbox --seed 42 --split-seed 42 --run runs/letterbox_seed42

保持相同的标注边界框及每侧10%扩展。最长边等比例缩放至224，居中填充到224×224，填充色RGB=(124,116,104)，接近预训练归一化均值。训练和验证都不再裁掉区域；训练仅保留水平翻转，因此同时取消了随机缩放裁剪。网络、训练轮数、冻结轮数、学习率、batch size、随机种子与固定数据划分不变。

这是一项预处理方案比较：训练增强和验证几何处理同时变化，不能单独把差异解释为填充带来的因果效果。新方案使用真实鸟框这一额外监督条件。最长边缩放可能让狭长目标占用较少的有效像素，不能预先保证优于中心裁剪。

letterbox_checks.json 保存了狭长输入两端保留检查和16项旧输入逐像素一致检查结果。更新前 train.py 快照保存在 cache/source_snapshots/train_before_letterbox.py。旧 checkpoint 未记录 resize_mode 时仍按 legacy 行为读取。

三方案汇总文件为 experiment_report.txt、summary.json、validation_results.csv、validation_predictions.csv、paired_differences.csv、bird_size_analysis.csv、performance_comparison.png、bird_size_comparison.png、validation_curves.png、qualitative_examples.png。旧两组结果从此前已保存的验证记录读取；新三组重新加载最佳模型评估，检查划分和受控参数一致；不评估官方测试集。

2026-11-04 完成：缩放填充三次验证Top-1为74.25%、75.08%、73.58%；均值74.31%±0.75%，Top-5 93.06%，Macro-F1 0.7397。相对整图平均提升4.00个百分点、中心裁剪提升6.86个百分点，三个种子均提升。小于10%边界框占图组（n=33）平均准确率为82.83%，需注意样本量。以上均为验证集结果，未评估官方测试集。完整记录见 runs/letterbox_comparison/experiment_report.txt。

## 整图与鸟框的 Letterbox 配对实验

两组使用相同的 Letterbox 预处理、训练增强和固定数据划分。整图组直接处理原始照片，鸟框组使用标注边界框并向每侧扩展 10%。每个种子训练 10 轮，前 2 轮冻结主干，按验证集 Top-1 选取最佳模型，并在同一批 1,200 张图像上比较。

| 种子 | 整图 Top-1 | 鸟框 Top-1 | 鸟框提升（百分点） |
| --- | ---: | ---: | ---: |
| 42 | 64.83% | 74.25% | +9.42 |
| 43 | 64.50% | 75.08% | +10.58 |
| 44 | 65.00% | 73.58% | +8.58 |
| 三种子汇总 | 64.78% ± 0.25% | 74.31% ± 0.75% | +9.53 |

汇总准确率为均值 ± 样本标准差。鸟框组依赖人工位置标注。[完整验证集对比 CSV](results/full_letterbox_comparison/validation_comparison.csv)

整图组的 checkpoint、训练曲线和逐轮指标位于 `runs/full_letterbox_seed42`、`runs/full_letterbox_seed43`、`runs/full_letterbox_seed44`。如需复跑，可指定对应种子和新的输出目录，例如：

    .\.venv\Scripts\python.exe train.py --resize-mode letterbox --seed 42 --split-seed 42 --run runs/full_letterbox_repeat_seed42

### 官方测试集结果

先按各次训练的验证集 Top-1 选择 `best.pt`，并列时取最早轮次。种子 42、43、44 的整图组分别使用第 10、9、10 轮，鸟框组分别使用第 10、10、9 轮。六个模型均在相同的 CUB-200-2011 官方测试集上评估，包含 5,794 张图像和 200 个类别。Macro-F1 是 200 个类别 F1 的等权平均。

| 指标 | 整图 + Letterbox | 鸟框 + Letterbox | 鸟框平均提升（百分点） |
| --- | ---: | ---: | ---: |
| Top-1 | 65.56% ± 0.62% | 75.79% ± 0.18% | +10.23 |
| Top-5 | 88.80% ± 0.12% | 93.90% ± 0.22% | +5.10 |
| Macro-F1 | 65.61% ± 0.67% | 75.86% ± 0.24% | +10.25 |

表中两组成绩为三个种子的均值 ± 样本标准差，提升值为同种子差值的均值。三个种子的三项指标均有提升。鸟框组在测试时使用数据集提供的真实边界框，每侧扩展 10%，因此结果对应已知鸟位置的识别条件。[逐种子配对结果 CSV](results/full_letterbox_comparison/test_comparison.csv) · [汇总 JSON](results/full_letterbox_comparison/test_summary.json)

六个实验的运行目录各自保存 `test_metrics.json`、`test_confusion_matrix.csv` 和 `test_predictions.csv`。复核单个模型时可以把 `--run` 指向新的输出目录，例如：

    .\.venv\Scripts\python.exe train.py --evaluate --checkpoint runs/full_letterbox_seed42/best.pt --run runs/test_recheck_full_letterbox_seed42

### 一键复现两种 Letterbox 方案

双击 `Reproduce_Letterbox.bat`，或在 PowerShell 中运行：

    .\Reproduce_Letterbox.bat

脚本按种子 42、43、44 运行整图和鸟框两组，使用已完成的训练，有 `last.pt` 的中断训练从断点继续，缺少的训练会自动启动。六个模型按验证集 Top-1 确定后，脚本重新计算验证集及官方测试集指标。`runs/full_letterbox_reproduction/` 中保存两份逐种子对比表 `validation_comparison.csv`、`test_comparison.csv`，以及测试汇总 `test_summary.json` 和各模型的测试预测、混淆矩阵。

如果要从零训练六组，可以指定一个新目录。使用同一目录再次运行可继续训练，生成的对比结果也在该目录下：

    .\Reproduce_Letterbox.bat --runs-dir runs/letterbox_fresh
