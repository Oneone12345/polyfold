# PolyFold

**A negative-results-driven study of whether AlphaFold2's methodology transfers to polymers.**

一个把 AlphaFold2 的方法论逐条搬到聚合物上、然后逐条证伪的实验记录，以及一个可复现的 Tg 基线。

> ⚠️ **这不是 SOTA，也不是一个新模型。** 这里没有新架构，用的都是 2020 年就有的东西（GNN + 条件向量 + 高斯 NLL + conformal）。它值钱的地方是**五条负面结论**和**一套严格到会打自己脸的评估流程**。

---

## 结果（骨架外推，测试集骨架与训练零重叠）

| 模型 | 测试 MAE | RMSE | R² |
|---|---|---|---|
| 训练集中位数（最笨基线） | 115.99 K | — | — |
| Ridge + Morgan 指纹 | 43.17 K | 57.44 K | 0.6003 |
| 随机森林（500 树） | 37.44 K | 51.11 K | 0.6835 |
| **XGBoost（2058 维特征）** | **35.68 K** | 49.45 K | 0.7038 |
| **PolyFold GNN（15.7 万参数）** | **32.72 K** | **47.66 K** | **0.7249** |

GNN 相对最强经典基线 **−8.3%**。这个对照是必须做的：不做的话，任何人第一句话就会是「你不如 XGBoost」。

高温区（Tg > 550 K）误差 41.44 K，比基线的 48.21 K 低 14%。

---

## 五条负面结论（本项目的主要产出）

### 1. AlphaFold2 的 recycling 在聚合物上无效（+0.1%）

recycling 是为「结构精修」设计的——需要一个可迭代收敛的中间态。Tg 是一步映射，没有中间态可精修。去掉它，MAE 只差 0.1%。

### 2. MSA 这条最强信息源直接消失

AF2 八成信息来自进化同源序列。合成聚合物没有进化史、没有同源库。这不是「效果差一点」，是整条路不存在。

### 3. 骨架外推下，conformal 的覆盖率保证不成立

名义 95% → 实际 92.5%。试了三条路全部失败：

| 校准方法 | 68% 覆盖 | 95% 覆盖 |
|---|---|---|
| 全局单一分位数 | 61.0% | 92.5% |
| 按预测值分箱 | 58.8% | 91.2% |
| 按相似度分箱 | 61.5% | 92.4% |

根因不是异方差，是**可交换性被破坏**：测试残差 q95 = 3.22，验证集只有 2.84（1.14 倍）。任何在验证集上算出的分位数都预测不了测试集需要多大。**这不是调参能修的，是数学前提问题。**

### 4. 预训练语料扩 6.7 倍，下游一点没涨

| 预训练语料 | 掩码准确率 | 下游 MAE |
|---|---|---|
| 14,884 条 | 92.1% | **32.82 K** |
| 100,000 条 | **93.7%** | 33.10 K |

预训练指标涨了 1.6 个点，下游反而不动。**预训练 loss 不能用来选模型**——它衡量「猜元素」，与「预测 Tg」没有单调关系。

### 5. 公开数据里根本没有带分子量的 Tg

查遍 PolyInfo、PolyMetriX、PolyBench26 和多个论文数据集：**没有一个带 Mn**。所以 Fox–Flory 方程在公开数据上无法验证。这解释了为什么所有人都在报「Tg 平台值」，也解释了为什么寡聚物行为是这块的空白。

---

## 一条正面结论：链级条件是效应最大的模块

共聚物数据上（42,966 条，按单体对分组无泄漏），把「组成 + 序列类型（交替/无规/嵌段）」喂进去 vs 不喂：

| 配置 | EA MAE | IP MAE |
|---|---|---|
| 带链级条件 | **0.0429 eV** | **0.0303 eV** |
| 不带 | 0.1429 eV | 0.1364 eV |
| 退化 | **+233%** | **+350%** |

对比一下 AF2 的招牌模块：recycling +0.1%、周期闭环 +5.2%。**链级条件的贡献比它们大两个数量级。**

---

## 快速开始

```bash
python -m venv .venv && .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 完整复现（含预训练 + 物理正则，CPU 约 25 分钟）
python -m scripts.reproduce

# 省略预训练，约 8 分钟
python -m scripts.reproduce --fast

# 单条推理
python -m polyfold.predict --smiles "*CC(c1ccccc1)*"          # 聚苯乙烯
python -m polyfold.predict --smiles "*CC(c1ccccc1)*" --n 30   # 聚合度 30
```

输出：

```
聚苯乙烯     376.5 K = 103.3 °C   （文献 ~100 °C）
n=30        355.7 K =  82.6 °C   （Fox–Flory 理论 351.9 K）
双酚A聚碳酸酯 422.0 K = 148.8 °C   （文献 ~150 °C）
```

---

## 项目结构

```
polyfold/
  chem.py             SMILES → 周期图（端口闭环），34 维原子特征
  data.py             条件向量（含聚合度缺失掩码）
  model.py            端口闭环 GNN + recycling + 高斯不确定性头
  realdata.py         清洗 / 去重 / Murcko 骨架分组划分
  train_real.py       真实数据训练（支持预训练初始化、物理正则）
  pretrain.py         掩码原子自监督预训练
  foxflory.py         Fox–Flory 物理约束（文献参数，非伪造数据）
  copo.py             共聚物链级模型（双单体编码 + 链条件）
  baseline.py         经典 ML 对照（Ridge / RF / XGBoost）
  eval_calibration.py 全局 vs 分箱 conformal
  ood.py              相似度-误差诊断
  predict.py          命令行推理
```

设计思路与全部实验细节见 [DESIGN.md](DESIGN.md)。

---

## 数据来源

| 数据 | 条数 | 来源 |
|---|---|---|
| 实验 Tg | 7,367 | [PolyBench26](https://github.com/rlearsch/PolymerBenchmark2026)（原始出处 PolyMetriX） |
| 共聚物 EA/IP | 42,966 | 同上 |
| 无标签 p-SMILES | 995,799 | [PI1M](https://github.com/RUIMINMA1996/PI1M)（MIT） |

数据不入库（体积原因），`scripts/reproduce.py` 会自动下载。下载镜像与校验方式见 [data/README.md](data/README.md)。

如果你用到这些数据，请引用原始工作：
- PolyMetriX, *npj Comput. Mater.* 2025
- PI1M, *Chem. Mater.* 2021
- Fox–Flory 常数来自 *Polym. Chem.* 2026 教育综述 Fig.7

---

## 局限（写在最前面，而不是藏在最后）

1. **没有新方法。** 架构是标准 GNN，创新点在实验设计而非模型。
2. **数字不可与文献直接比。** 这里的 32.72 K 是骨架外推；文献里 25–31 K 多为随机划分。不同考题的分数没有可比性。
3. **高温区仍然差**（41 K），因为训练数据里 550 K 以上的样本只有 190 条。
4. **没有 3D 构象**，所以对氢键/偶极主导的体系（PMMA、尼龙）系统性偏差大。
5. **单种子实验**，0.3 K 量级的差异应视为噪声。

---

## License

代码 MIT。数据遵循各自原始许可。
