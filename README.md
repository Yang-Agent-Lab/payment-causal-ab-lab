# Payment Causal A/B Lab

支付转化实验、观察性因果推断与风险干预策略的端到端数据科学实验室。项目以可检查的 SQL、统计估计和样本外策略评估，展示如何同时考虑转化、误伤与欺诈损失。

**数据声明：主要基准完全由程序合成，潜在结果由生成机制给出；它不是半合成数据，也不是任何公司的真实交易或生产结果。**公开数据接入使用单独的分析入口。文中的金额为模拟货币单位，结果不能外推到实际收益。

## 导航

- [快速开始](#快速开始)
- [实验指标与 A/A 校准](#实验指标与-aa-校准)
- [观察性因果估计](#观察性因果估计)
- [风险策略与样本外评估](#风险策略与样本外评估)
- [公开数据接入](#公开数据接入)
- [目录与方法边界](#目录与方法边界)

## 快速开始

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m payment_causal_ab.run_all
```

入口通过 DuckDB 实际执行 SQL，生成 `docs/assets/metrics.json`、指标与策略 CSV、四张 300 DPI 图片。计算随机种子固定；依赖版本或计算平台变化可能导致轻微差异。

## 实验指标与 A/A 校准

支付成功率为成功交易数之和除以尝试次数之和；Delta 方法先按用户计算影响值，再按用户计算标准误。同一用户交易相关时，逐单二项标准误会低估不确定性。下表来自 1,000 次无真实处理效果的模拟，每组 500 个用户，每人 1–8 笔交易，用户成功概率来自 Beta 分布。

| 两组差异的标准误 | 平均标准误 | 5% 水平假阳性率 |
|---|---:|---:|
| 用户聚类 Delta | 0.01947 | 5.2% |
| 朴素逐单二项 | 0.01460 | 13.9% |

另一个 1,000 次 A/A 模拟中，CUPED 将效应估计方差降低 **35.83%**；固定终点、反复查看传统 p 值、正态混合连续有效检验的假阳性率分别为 **4.5%、26.1%、1.5%**。该连续检验要求模型中的独立标准正态增量假设，不能直接移植到任意支付指标。代码还演示 SRM 卡方检验以及 BH、Holm 多重检验校正。

![CUPED and sequential testing](docs/assets/01_cuped_variance_and_peeking.png)

## 观察性因果估计

80 次独立模拟中，选择进入规则的概率依赖用户风险与金额等特征；每次以该样本生成的反事实为真值。DID 的真值为已处理用户平均效应，其余方法为样本总体平均效应。覆盖率是覆盖对应样本真值的经验比例，80 次模拟的不确定性较大。

| 方法 | 平均偏差 | RMSE | 95% 区间经验覆盖率 |
|---|---:|---:|---:|
| Naive | 1.1629 | 1.1675 | 0.00% |
| PSM，AI 2006 方差 | -0.0202 | 0.0986 | 98.75% |
| IPW | -0.0207 | 0.1163 | 100.00% |
| AIPW | -0.0108 | 0.0669 | 96.25% |
| DID，处理组效应 | 0.0021 | 0.0396 | 93.75% |

PSM 使用双向、一对一、有放回匹配；同组 3 个近邻估计条件结局方差，再结合匹配复用次数和个体匹配效应，以 [Abadie–Imbens 2006 定理 7](https://economics.mit.edu/sites/default/files/publications/LARGE%20SAMPLE%20PROPERTIES%20OF%20MATCHING%20ESTIMATORS.pdf) 估计方差。**这里将拟合得到的倾向得分视作固定值，未实现 [Abadie–Imbens 2016](https://www.gsb.stanford.edu/faculty-research/publications/matching-estimated-propensity-score) 对倾向得分估计的方差调整。**因此上述区间是 2006 固定得分近似，98.75% 是本模拟的实测覆盖率，不能当作一般情况下有效性的证明。匹配偏差、重叠不足和未测混杂同样可能影响推断。

AIPW 采用交叉拟合；IPW 区间使用将估计倾向得分视为给定的近似标准误。DID 平行趋势在合成数据中由设计保证，事件研究和时间、组别安慰剂只能辅助诊断，不能证明真实数据满足平行趋势。匹配图的平衡诊断针对处理组匹配样本。

![Event study and covariate balance](docs/assets/02_did_event_study_and_smd.png)

![Causal estimator bias](docs/assets/03_causal_estimator_benchmark.png)

## 风险策略与样本外评估

样本分为训练 6,000、验证 2,000、测试 2,000。T、X 和双重稳健学习器只在训练集拟合；验证集用随机处理的转换结果选择干预阈值；最终四项策略、Qini 和 AUUC 使用独立测试集。测试集策略收益直接使用合成机制给定的潜在期望结果，真实业务中这些反事实不可同时观测。图中的灰线是验证集离散阈值的描述性前沿，彩色点是测试集的四个固定策略，不代表对测试集寻找最优阈值。

| 测试集策略 | 干预率 | 合法用户误伤率 | 每用户净收益 |
|---|---:|---:|---:|
| 全放行 | 0.00% | 0.00% | 54.153 |
| 全量二次验证 | 100.00% | 10.16% | 81.614 |
| 固定风险阈值 | 28.25% | 1.44% | 76.107 |
| 增量模型分层 | 73.55% | 6.85% | 82.819 |

分层策略相对于全量二次验证增加每用户净收益 1.205 模拟货币单位，约 1.48%，合法用户误伤率降低 3.31 个百分点。**全量二次验证并非全量拒绝**：模型设定对合法用户产生 10% 的拒绝概率，对欺诈损失有缓解作用；误伤率由独立合成的合法与拒绝标签估计。净收益是基于条件期望的模拟量，图中前沿来自验证集而非独立测试集的策略优化。

![Uplift and risk policies](docs/assets/04_risk_uplift_qini_pareto.png)

## 公开数据接入

自行按许可获取 [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) 或 [Criteo Uplift Prediction](https://ailab.criteo.com/criteo-uplift-prediction-dataset/)。CLI 接收本地 CSV：

```bash
.venv/bin/python -m payment_causal_ab.public_data ieee /path/to/train_transaction.csv
.venv/bin/python -m payment_causal_ab.public_data criteo /path/to/criteo.csv --assignment-probability 0.5
```

IEEE 入口只做欺诈率和金额描述，不把欺诈标签当成干预；Criteo 入口使用 `f0`–`f11` 中存在的处理前特征，计算独立留出集的转换结果排序与 Qini，必须传入该数据实际实验设计的分流概率，`0.5` 仅为命令格式示例。Criteo 是广告数据，不是支付数据；`exposure` 不作为预测特征。测试用人工构造的同列名 CSV 检验格式和端到端计算，**不是原始公开数据，也未验证完整真实文件运行**。

## 目录与方法边界

| 路径 | 内容 |
|---|---|
| `sql/01_payment_funnel_metrics.sql` | 用户与交易汇总、转化和净 GMV |
| `sql/02_srm_and_covariate_balance.sql` | 首笔交易、分流人数和实验前特征 |
| `sql/03_risk_tradeoff_features.sql` | 同用户历史窗口、拦截、误伤和净额示例 |
| `payment_causal_ab/` | 数据生成、实验、因果、增量学习与公共数据入口 |
| `tests/` | 统计公式、SQL、数据切分和格式适配测试 |

SQL 示例将随机实验分组当作演示性的拦截标签，并非真实策略；真实项目还要根据标签可观测时间处理延迟拒付，避免未来信息泄漏。策略成本、选择性标签、时序漂移、强干预及跨地区适用性都需要实际业务设计和独立验证。
