# Payment Causal A/B Lab

面向支付转化与交易风控的实验与因果推断练习项目。**全部支付数据均由代码生成，带已知潜在结果；不是任何公司的生产数据，也不能视作真实业务效果。** IEEE-CIS 和 Criteo 的字段适配仅用于读取与重命名；前者没有随机处理标签，不能直接用于估计因果效应，后者是广告数据，不是支付数据。

## 运行

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m payment_causal_ab.run_all
```

输出放在 `docs/assets/`，包含表格、指标 JSON 和四张图。固定种子使结果在相同依赖环境下可重复；不同依赖版本可能出现差异。

## 方法与解释

- `sql/01_payment_funnel_metrics.sql`：用户与交易粒度的支付成功率和净 GMV；`02`：用户分流与预处理协变量；`03`：窗口历史与策略结果。运行入口用 DuckDB 真正执行 SQL，并输出 CSV。
- 实验：卡方 SRM、用户聚类比率 Delta 标准误、CUPED、固定终点与重复查看检验的 A/A 模拟、正态混合似然比的 anytime-valid p 值、BH 与 Holm。序贯检验模拟的是独立标准正态增量，在此假设之外不能直接沿用。
- 观察数据：已知选择机制与反事实，比较朴素、双向最近邻匹配、IPW、交叉拟合 AIPW 和 DID。DID 在本设定估计已处理组平均效应，其他方法估计总体平均效应；比较误差时使用各自真实目标。DID 的事件研究以处理前一期为基准。匹配后的 SMD 是 ATT 诊断。
- 风控：用独立随机处理的训练集拟合三种异质效应模型，在留出集计算基于随机处理的增量收益曲线及减去随机排序面积的 Qini 系数。政策净值按已知潜在结果计算，而不是宣称可在真实业务中观测所有反事实。

## 本机模拟结果

1,000 次 A/A 模拟中，CUPED 对实验效应估计的方差降低 **35.83%**；固定终点、反复查看及连续有效方法的假阳性率分别为 **4.5%、26.1%、1.5%**。这些是特定模拟设定下的结果。

| 方法 | 平均偏差 | RMSE | 95% 区间覆盖率 |
|---|---:|---:|---:|
| Naive | 1.1629 | 1.1675 | 0.0% |
| PSM | -0.0202 | 0.0986 | 未实现 |
| IPW | -0.0207 | 0.1163 | 100.0% |
| AIPW | -0.0108 | 0.0669 | 96.25% |
| DID（处理组目标） | 0.0021 | 0.0396 | 93.75% |

以上为 80 次模拟，覆盖率精度有限。以全量干预为基线，分层策略的每用户模拟净收益从 81.304 增至 82.475，增加 1.171 个货币单位，约 **1.44%**；正常用户误伤率从 8.90% 降至 6.43%。金额单位为模拟货币单位，不是实际收入。

## 当前限制

最近邻匹配的有效置信区间尚未实现：普通重抽样对固定最近邻匹配并不普遍有效，因此 PSM 的覆盖率标记为缺失，不冒充已验证的 95% 覆盖率。IPW 的区间将估计倾向得分视为给定，是近似而非完整方差；DID 区间也只对应本模拟的独立个体。事件研究的单期误差条与安慰剂是诊断，不能证明平行趋势。SQL 第三份脚本将随机分组作为示例拦截策略，不能解读为真实线上风控规则。帕累托线限于留出样本上的离散阈值扫描，不能用同一样本选择阈值后当作独立验证。误伤率与净值由合成机制指定，且评估样本有限；实务中需要考虑延迟拒付、干预成本、选择性标签和策略部署约束。

## 图表

![CUPED and sequential testing](docs/assets/01_cuped_variance_and_peeking.png)
![Event study and balance](docs/assets/02_did_event_study_and_smd.png)
![Causal benchmark](docs/assets/03_causal_estimator_benchmark.png)
![Uplift and policies](docs/assets/04_risk_uplift_qini_pareto.png)

## 公共数据接入

`payment_causal_ab.public_data.ieee_cis(path)` 接受 IEEE-CIS `train_transaction.csv`；`criteo(path)` 接受 Criteo Uplift CSV。数据需自行从 [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) 和 [Criteo Uplift Modeling Dataset](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) 按其许可获取。适配器只验证必需列并重命名，不会自动把公共数据接入上面的合成基准或制造反事实。
