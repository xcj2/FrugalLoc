# FrugalLoc 论文结果

本目录提供复现论文七张实验表和两幅参数敏感性图所需的数据和脚本。

| 论文表格 | 文件 |
|---|---|
| 表1：定位效果 | tables/rq1.csv |
| 表2：各问题类型的 Top-1 命中数差异 | [逐例问题类型](labels/rq1_issue_types.jsonl) 和 [统计脚本](evaluation/table2.py) |
| 表3：定位成本、准确率和效率 | tables/rq2.csv |
| 表4：阶段成本 | tables/rq2_stages.csv |
| 表5：最终重排序的准确率和 token 用量 | [逐例用量](costs/rq2_code_tokens.csv) 和 [汇总表](tables/rq2_code_tokens.csv) |
| 表6：组件消融 | tables/rq3.csv |
| 表7：不同模型下的定位准确率、耗时和 token 消耗 | tables/rq4.csv |

- predictions：表格对应的逐实例文件和函数排名。
- targets：统一评价目标。
- costs：对应实例的耗时和输入输出 token 数，RQ2 另含估算费用。
- settings.json：实验分组、评价口径和固定参考单价。
- evaluation/compute_metrics.py：仅用Python标准库即可复算和校验。

在 `results/` 目录运行 `python evaluation/compute_metrics.py --check` 校验表 1 和表 3 至表 7，包括消融降幅。运行 `python evaluation/compute_metrics.py --write-tables` 重新生成这六个 CSV 文件。

在同一目录运行以下命令，即可离线复算表 2。

```bash
python evaluation/table2.py
```

脚本按查询生成阶段得到的问题类型分组，仅统计有函数级评价目标的实例。Lite 和 Verified 共有的实例只计一次，采用 Verified 的记录。每组输出实例数和函数级 Top-1 命中数之差（FrugalLoc 减去 CoSIL）。结果以 CSV 格式输出到终端，不改动已保存的表格。

准确率、MAP和MRR使用0–1数值，ER为百分比，drop_pp为未四舍五入前计算的百分点降幅。预测先按首次出现去重，再截取前k名；AP@5的分母为全部相关目标数。文件级和函数级分别排除无评价目标的实例，各配置采用相同的评价分母。Java使用完整方法签名区分重载。

表 7 和表 3 在两个 Python 数据集上分别使用相同的 50 例。Qwen 与表 3 中的 FrugalLoc 共用函数排名和成本记录，DeepSeek 和 GPT 的用量记录位于 `costs/rq4/`。耗时单位为秒，time_kind 标明采用全流程实测耗时或各阶段耗时与流程开销之和。表 3 的 _k 列以千 token 为单位，表 4 和表 7 使用平均每例的实际 token 数。表 7 统计大语言模型输入和输出 token 之和。

表 3 的耗时和 token 统计覆盖每个子集的全部 50 例，total_usd 为这 50 例的估算 API 总费用。Hits per Dollar 和 Hits per Hour 仅统计有函数级目标的实例（Lite 和 Verified 各 46 例，Java 45 例）。将函数级 Top-1 命中数分别除以这些实例的总费用（美元）和总耗时（小时），分母包括未命中的实例。计算时使用未舍入的数值。

## 表 5 的文本与图像对照

两个条件使用相同的可疑函数、源码行和函数关系图。用数据集名和实例 ID 配对[带标记的文本组预测](predictions/rq2_text.jsonl)与各数据集已有的 `predictions/rq2/<dataset>/frugalloc.jsonl` 图像组预测。Top-1、Top-3、Top-5 只统计有函数目标的报告（Lite 46、Verified 46、Java 45），空排名计为未命中。

[逐例用量](costs/rq2_code_tokens.csv)只覆盖最终重排序请求。每组取全部 50 例的接口输入与输出 token 之和的均值，包含提示词和关系图。按未舍入的总数计算降幅 `100 × (1 − 图像组总量 / 文本组总量)`。在 results 目录运行 `python evaluation/compute_metrics.py --check` 可离线复算核对。

[文本对照代码](evaluation/text_control.py)的 request 函数接收原系统提示词、用户提示词、渲染前的源码块和关系图 PNG 字节，Java 使用 java=True。它生成 Qwen3.8-Flash 请求参数，保留行号，用 ANCHOR、CONTEXT、PLAIN 标记源码。复算表格无需调用模型。

## 图 5 和图 6 的参数敏感性实验

在 `results/` 目录运行以下命令。第一条校验参数组合，其余两条以 CSV 格式输出绘图数据。

```bash
python evaluation/sensitivity.py
python evaluation/sensitivity.py --figure 5
python evaluation/sensitivity.py --figure 6
```

- [图 5](sensitivity/file_offsets.csv)统计 Lite 的 300 份报告在 13 个 RRF 偏移量下、文件重排序前的 Top-10 和 Top-50 命中数。论文选用 30，以 60 作对照。
- [图 6](sensitivity/function_weights.csv)统计 Lite 上 274 例在函数重排序前的命中数。图 a 按 Top-30 命中数统计全部 952 组权重。所选权重 (0.014, 0.024, 0.044) 命中 242 例，对应柱高 339 表示有 339 组取得该成绩。[零权重对照](sensitivity/zero_weights.csv)不计入网格。
- 图 b 将所选权重与 Top-30 命中 243 例的 42 组逐一比较。每行分别统计所选权重在该截断位置命中更多、相同、更少的组合数，三项合计为 42。
- `eligible` 表示该组合是否通过原实验的筛选。相对参考排名，Lite 在 Top-1、3、5、10、20 的命中数下降量之和不能超过 2，Verified 开发子集在上述指标和 Top-30 的下降量之和也不能超过 2。其他指标的上升不抵消下降。15 组通过筛选的组合中，选用的权重在 Lite 上达到最高的 242 例。

脚本使用已保存的命中数，不重新执行检索。运行 `python evaluation/figure6.py` 可输出论文双栏图使用的 TikZ 代码。
