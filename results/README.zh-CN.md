# FrugalLoc 论文结果

本目录保存论文的六张实验表、最终逐实例预测、评价目标和逐实例成本汇总。

| 论文表格 | 文件 |
|---|---|
| 表1：定位效果 | tables/rq1.csv |
| 表2：各问题类型的 Top-1 命中数差异 | tables/rq1_issue_types.csv |
| 表3：成本及对应子集准确率 | tables/rq2.csv |
| 表4：阶段成本 | tables/rq2_stages.csv |
| 表5：组件消融 | tables/rq3.csv |
| 表6：跨模型定位效果 | tables/rq4.csv |

- predictions：表格对应的逐实例文件和函数排名。
- targets：统一评价目标。
- costs：对应实例的时间、输入输出token及估算美元费用。
- settings.json：实验分组、评价口径和固定参考单价。
- evaluation/compute_metrics.py：仅用Python标准库即可复算和校验。

运行 `python evaluation/compute_metrics.py --check` 校验可由逐实例数据复算的五张表，包括消融降幅。运行 `python evaluation/compute_metrics.py --write-tables` 重新生成这五个 CSV。表 2 提供论文中的汇总数值。复算可离线完成。

准确率、MAP和MRR使用0–1数值，ER为百分比，drop_pp为未四舍五入前计算的百分点降幅。预测先按首次出现去重，再截取前k名；AP@5的分母为全部相关目标数。文件级和函数级分别排除无评价目标的实例，各配置采用相同的评价分母。Java使用完整方法签名区分重载。

时间单位为秒，token的_k列为平均每例千token，表 4 为每例原始 token 数的平均值。total_usd为50例的估算美元总费用。Python FrugalLoc时间为阶段及流程开销汇总，Java为实测完整流程时间；成本使用记录完整的已完成尝试，并计入这些尝试内的重试。表6的Qwen预测与RQ1对应固定子集的预测逐例一致。
