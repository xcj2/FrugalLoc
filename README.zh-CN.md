# FrugalLoc 源码

本目录包含Python和Java主流程、当前多模态函数重排序配置、组件消融入口及跨模型复核入口。

## 安装与检查

使用Python 3.12或3.13，并安装Git和Graphviz（`dot`）。

```bash
python -m pip install -e ".[java]"
python -m frugalloc doctor
python -m unittest discover -s tests -v
```

在进程环境中设置`OPENAI_API_KEY`和`OPENAI_BASE_URL`。`.env.example`仅说明变量名，程序不自动加载`.env`；真实凭证不应写入源码。可通过`FRUGALLOC_HTTP_PROXY`配置网络代理。

## 主流程

```bash
python -m frugalloc prepare --dataset data/lite.jsonl --instance-id INSTANCE_ID
python -m frugalloc plan --dataset data/lite.jsonl --instance-id INSTANCE_ID --output runs/example
python -m frugalloc run --dataset data/lite.jsonl --instance-id INSTANCE_ID --output runs/example
```

`prepare`准备指定提交的源码快照，可能下载仓库，但不调用模型；`plan`仅检查和显示阶段计划；`run`实际调用模型。执行时使用新输出目录，结果包括阶段文件、逐请求用量、时间及`final_predictions.jsonl`。

Verified增加`--dataset-name SWE-bench/SWE-bench_Verified`。Java增加`--language java --java-repo-root .cache/frugalloc/java`。Java保留自身解析与结构排序，函数融合、评分和源码选择已接入共享内核。

## 消融与跨模型

`ablation`支持`without-file`、`without-function-reranking`和`without-multimodal`三个变体，默认只显示计划，增加`--execute`才执行。

RQ4 在 Lite 和 Verified 上分别使用与 RQ2 相同的 50 份报告。用各模型执行完整流程，命令见 [复现说明](docs/reproduction.md)。模型支持`qwen3.8-flash`、`gpt-6.2-sol`和`deepseek-flash`，请求参数按照相应模型配置。GPT 使用非流式请求，推理程度为 low；Qwen和DeepSeek关闭思考。

`freeze-review`可以把已有复核输入中的提示、图像和函数身份映射导出为独立输入包。`rq4`逐项验证后复核，不重新生成上游结果，也不重新压缩已有图像。输入包必须对应同一个上游模型。命令和格式见`docs/reproduction.md`。

源码中不包含历史实验日志、失败调度器、其他基线或真实密钥。论文对应的结果单独保存在仓库`results/`目录。[结果说明](results/README.zh-CN.md)提供表 1 至表 7 的复算方法和图 5、图 6 的数据生成命令。离线验证范围见`docs/validation.md`和`validation_report.json`。
