# 中药处方推荐｜最终提交复现

本仓库复现课程竞赛的最终提交版本 `diversity_mixed`。先对 805 味药进行多路评分，保留 40 味候选，再通过按药方分组的三折训练拟合双目标岭回归排序器，输出 5 味药。

## 1. 下载项目

在 GitHub 仓库首页选择 Code → Download ZIP，解压后进入包含 `reproduce.py` 的目录。课程数据及预计算向量已随项目提供，无需另行下载模型、指定数据路径或准备历史预测。请勿用 Excel 重新保存 CSV。课程材料仅供授权评阅和复现使用。

```text
data/
  items.csv
  symptoms.csv
  train_interactions.csv
  user_features.csv
  test.csv
features/
  symptom_bge.npz
  herb_bge.npz
```

## 2. 安装并运行

在本仓库根目录打开终端。已验证的环境为 Windows、Python 3.12.2、NumPy 1.26.4、PyTorch 2.5.1+cpu，使用 4 个 CPU 线程。

```bash
conda create -n herb2026 python=3.12.2 pip -y
conda activate herb2026
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python reproduce.py
```

环境安装只需执行一次。再次运行时，请先激活环境，再使用 `python reproduce.py --output-dir result_repeat` 指定新的输出目录，避免覆盖之前的结果。

## 3. 核对输出

默认生成 `result_transfer/submission.csv`，采用带 BOM 的 UTF-8 编码。表头为 `user_id,item_ids`，每条测试记录占一行，第二列为按预测分数排序的 5 个不同药品编号。共 6,753 条预测。

程序从 27,012 条有标签记录重新训练，写入文件后计算 SHA-256。与原始提交文件一致时打印 PASS。校验失败时程序以非零状态退出，请检查输入、软件版本和 CPU 环境。不同平台的浮点计算可能存在差异。

```text
364c5be6eab8453710728f35c7b06b605f46e2b66595b6daff34c6b73c725920
```

## 4. 代码范围

- `reproduce.py` 固定已选定的最终方案，训练、预测并核对输出。
- `data.py` 沿用课程提供的数据读取及提交文件写入函数。
- `transfer_candidates.py` 计算症状频率比、共现、检索与其他候选分数。
- `transfer_rank.py` 完成候选筛选、统计特征提取、分组折外训练和重排序。

本版本仅复现最终提交，不重复开发集选模、双塔训练或消融实验。最终算法使用症状向量，药品向量 `herb_bge.npz` 随课程特征一并保留。仓库不包含任何预测结果。
