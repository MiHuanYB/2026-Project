# 智能座舱人脸表情识别课程项目

组长任知瑜（2452531）负责身份识别和组内对接。当前可直接演示身份识别，复算 Pins 上的两种匿名化对照。匿名化组可以调整同一个图像函数。表情组可以直接在 FER-2013 上训练起步模型，或接入自己的预测函数。

## 先跑一张图

在本目录打开 PowerShell。使用 Python 3.10 或更高版本，在自己的 Python 环境安装基础依赖。本项目已附带人脸模型和平均脸模板，身份演示可离线运行。下面的 `$pins` 指向直接包含各人文件夹的目录。若使用课程下载包，将它改为解压后的 `105_classes_pins_dataset` 目录。

```powershell
python -m pip install -r requirements.txt
$pins = "../实验数据/Pins"
python demo.py "$pins/pins_Adriana Lima/Adriana Lima111_14.jpg" --out demo
```

打开 `demo/comparison.png` 可并排查看原图（左）与匿名图（右）。`demo/predictions.json` 给出两张图的身份预测。演示默认使用强度 0.65 的平均脸混合。身份模型在训练过的 105 人中选一人，展示身份时请选择 Pins 内的人物。表情组训练完成后，在同一命令末尾加 `--expression-model models/fer_expression.pt` 即可同时显示两次表情预测。

## 任知瑜负责的身份识别

| 环节 | 做法与输出 |
| --- | --- |
| 数据划分 | 每个人的照片分别划分训练、验证、测试集。随机种子为 42，按文件内容去除完全相同的副本，标签冲突的相同文件全部排除。测试图片不参与拟合和选型。固定清单为 `results/pins_split.csv`。 |
| 特征和训练 | YuNet 定位五点，SFace 输出单位长度的 128 维特征。固定两个预训练网络，仅用训练集拟合平均特征分类器和正则化线性分类器。按验证集准确率选择，详见 `results/training.json`。 |
| 前后比较 | 逐张读取同一测试样本的原图和匿名图，两侧共用分类器和预处理。检测失败时中心裁剪并照常分类。每种方法均输出逐图预测 `pairs.csv` 和总计 `summary.json`。 |
| 组织联调 | 组长发固定清单与方法名。匿名化组返回图片，表情组返回同一批图片的成对预测。组长核对样本数、方法和参数，汇集三个课程指标，按逐图记录组织案例分析与演示。 |

本次公开副本包含 105 人、17,533 张图，清理后训练、验证和测试各有 12,268、2,632 和 2,632 张。平均特征法和线性分类器在验证集上分别为 99.28% 和 98.97%，因此选用平均特征法。

| 已运行的 Pins 测试 | 原图正确数及准确率 | 匿名图正确数及准确率 | 下降百分点 | 匿名侧中心裁剪数 |
| --- | --- | --- | --- | --- |
| 平均脸混合 0.65 | 2,620 / 2,632（99.54%） | 2,519 / 2,632（95.71%） | 3.84 | 0 |
| 像素化 8 × 8 | 2,620 / 2,632（99.54%） | 20 / 2,632（0.76%） | 98.78 | 2,632 |

原图侧没有使用中心裁剪。平均脸混合保留了大量可辨认身份的信息。像素化破坏了自动检测，保留全部样本重新按中心裁剪识别后，身份正确率很低。最终应结合 FER 的真实测试结果选择匿名方案。下降百分点以未四舍五入的准确率计算。

### 复算身份结果

本机的匿名图已保存在相邻的实验数据目录。取得同一批原图后，也可以用下面的命令重新生成。这两条生成命令分别使用已附的平均脸模板和 8 × 8 网格。

```powershell
$pins = "../实验数据/Pins"
python anonymize.py apply --manifest results/pins_split.csv --images "$pins" --output "../实验数据/Pins_template065" --mode template --template models/mean_face.png --strength 0.65
python anonymize.py apply --manifest results/pins_split.csv --images "$pins" --output "../实验数据/Pins_mosaic8" --mode mosaic --blocks 8
python identity.py evaluate --manifest results/pins_split.csv --images "$pins" `
  --anonymous "../实验数据/Pins_template065" --method template065 --out results/template065 `
  --also mosaic8 "../实验数据/Pins_mosaic8" results/mosaic8
```

两种方法共用原图预测，各自输出逐图记录和汇总结果。只评价一种方法时，省略 `--also` 及其三个参数。

要从零重训同一划分，用下列命令把新模型和日志另存。更换数据版本时，先用对应图片制作新清单，然后全程使用同一清单及其训练出的权重。单独复算测试可用压缩包中的原清单和模型。

```powershell
python make_manifest.py pins "$pins" results/pins_rebuilt.csv
python identity.py train --manifest results/pins_rebuilt.csv --images "$pins" --model models/pins_rebuilt.npz --log results/rebuilt_training.json
```

## 另外两组怎样接入

清单为 UTF-8 CSV，列名固定为 `path,label,split`。以原图的相对路径作为编号，路径用 `/`，划分使用 `train`、`val`、`test`。匿名图沿用原子目录和主文件名，扩展名统一为 `.png`。例如，原图 `pins_A/001.jpg` 对应匿名目录中的 `pins_A/001.png`。每个数据集、每种匿名参数各用一个输出目录。验证时在生成和评价命令中都加入 `--split val`。

**匿名化组**修改 `anonymize.py` 的 `anonymize` 函数即可，输入一张 PIL 图片并返回一张同尺寸图片。预实验使用的平均脸来自 64 张 CelebA-HQ 参考图。重建模板及试验新强度的示例如下，验证完毕后将一套模板和参数交给两支识别小组。

```powershell
python anonymize.py template "../实验数据/CelebA-HQ_64" models/mean_face_rebuilt.png
python anonymize.py apply --manifest results/pins_split.csv --images "$pins" --output "../实验数据/Pins_template085" --mode template --template models/mean_face_rebuilt.png --strength 0.85 --split val
```

在 315 张 Pins 验证图上，原图认对 312 张，混合强度 0.65、0.85、0.95 分别认对 291、234、169 张。每个身份按 `20261127/` 加图片相对路径的 UTF-8 字节计算 SHA-256，升序取前 3 张。0.85 和 0.95 可供表情组在 FER 验证集比较，再决定统一的测试参数。

**表情组**使用包含 `train` 和 `test` 的 FER-2013 根目录。子目录名为 `angry, disgust, fear, happy, neutral, sad, surprise`。只有表情模块需要额外安装 PyTorch。起步代码使用 48 × 48 灰度输入和三层卷积，最多训练 20 轮，验证准确率连续 4 轮未提升就停止。包内没有正式 FER 权重和成绩，训练完成后即可用同一个模型成对预测。

```powershell
python -m pip install "torch>=2.3,<3"
$fer = "../实验数据/FER-2013"
python make_manifest.py fer "$fer" results/fer_split.csv
python expression.py train --manifest results/fer_split.csv --images "$fer"
python anonymize.py apply --manifest results/fer_split.csv --images "$fer" --output "../实验数据/FER_template065" --mode template --template models/mean_face.png
python expression.py evaluate --manifest results/fer_split.csv --images "$fer" --anonymous "../实验数据/FER_template065" --method template065 --out results/fer_template065
python team_eval.py joint --identity results/template065/summary.json --expression results/fer_template065/summary.json --out results/joint_template065.json
```

如果表情组选用自己的模型，直接向 `team_eval.evaluate_expression` 传入 `predict(image)` 函数即可，此函数接收一张 RGB 图片并返回一个英文表情名。也可以交三列的 CSV（`path,original_prediction,anonymous_prediction`），用下面的命令计算一致率。程序会检查重复记录、缺图、多出的记录和非法标签。两种预测相同即计为一致，和真实表情的符合程度另行统计。

```powershell
python team_eval.py expression --manifest results/fer_split.csv --predictions results/fer_pairs.csv --method template065 --out results/fer_external_summary.json
```

联合结果同时保留 Pins 与 FER 各自的样本数。组长为同一套参数约定同一个方法名。项目自身生成的结果还会核对网格或混合强度及模板摘要。用外部模型交 CSV 时，由两个小组确认用的是同一批匿名图和同一版本的设置。

数据集、公开副本版本、模型来源、许可证和生成式人工智能使用情况见 [第三方资源说明](SOURCES.md)。
