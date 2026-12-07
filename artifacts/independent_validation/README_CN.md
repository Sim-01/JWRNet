# JWRNet 独立测试：训练轮次验证

## 数据与实验

本次使用已经训练完毕的三组随机种子模型，仅推理，不训练、不微调。
预先冻结的实验协议是 `artifacts/independent_validation_protocol.md`，其 SHA256
为 e97722c66e29b33f6d26310cea116ae811b3fc48bb2d987e3880ad48e8e848e1。

Marmousi2 新区域来自 AGL Elastic Marmousi，原模型共13601个原始道，间隔1.25 m。
原实验选取4240–9350 (stride 10)，西、东新区域分别为800–3350及10200–12750
(stride 10)，均256道，时间采样1536、2 ms。使用与原来一致的声阻抗界面反射率与
两程时最近时间采样点累加方案；中心区域重算与原数据逐元素相同。两侧是空间独立的
新区域，但来自同一地质模型。Folded、Faulted、Pinchout 是完全新生成的合成反射率，
不是野外实测数据，也不是已经公开的独立基准模型。

对于5个剖面，每个测试4个预设波形/噪声条件。三个新噪声实现与原三个训练随机种子
完全交叉，共900次 JWRNet 推理（5剖面×4条件×9组合×5检查点），以及主条件下
60次 LISTA 推理。全部完成耗时206.15 s（PyTorch 2.5.1+cpu，3 CPU线程）。
JWRNet 所有检查点初始化40 Hz，LISTA 35 Hz 的已知真值是额外参考，LISTA 40 Hz
与JWRNet初始化一致。LISTA 权重选自之前独立合成验证集，并未使用本次测试数据。
反射率指标只用于评价，不参与训练。所有测试数据和噪声固定，模型候选训练轮次不变。

## 文件说明

- `validation_raw.csv`: 完整960条推理指标。
- `validation_summary.csv`: 每种实验条件、数据集分组、算法的均值及反射率 NRMSE 标准差。
- `paired_case_comparisons.csv`: 两个候选检查点相对于各参照检查点的配对差值。
- `data_provenance.csv`: 数据来源、道号、非零反射率比例和SHA256。
- `independent_reflectivity.npz`: 五组独立反射率及两侧的原始道号。
- `output/` 中图像为完整实验结果的可视化；里程碑曲线、对比剖面和域间误差对照图。

## 复现

在本工程根目录安装 PyTorch、NumPy、SciPy 和 Matplotlib 后运行：

```sh
python experiments/revision/independent_validation.py --cached-data
python experiments/revision/summarize_independent_validation.py
```

`--cached-data` 逐一校验归档数据的 SHA256，无需重新解压完整 SEG-Y 模型。若要重建
原始数据，按照目录 `local_data/elastic-marmousi-model/model/` 放入原始
Vp、Density SEG-Y 文件后，去掉 `--cached-data`。具体来源见 `SOURCE_README` 和
`SOURCE_LICENSE`。

## 评价边界

反射率 NRMSE 按归一化窗口整体增益对齐后的误差。干净地震重建 NRMSE 不增益对齐。
子波算子 NRMSE 是六个深度块的算子误差平均。主频 MAE 是六块主频绝对误差均值。
以上新数据均有参考反射率及子波；原四组野外数据仅有观测地震，误差是数据拟合而非
真实反射率精度。原四组实际数据已用于早期的候选轮次分析，不是本次独立测试集。
本实验确认 +1250/+1500 优于原模型，但并不证明它们在合成数据上是全局最优训练轮次。

Marmousi2 源数据：AGL Elastic Marmousi, Gary S. Martin, Robert Wiley,
Kurt J. Marfurt (University of Houston), Copyright 2004 Allied Geophysical
Laboratory; CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
本归档包含从原始模型计算的时间域反射率子集；保留原始声明与许可文件。
