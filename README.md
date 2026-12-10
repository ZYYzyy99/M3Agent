简单说优先看[会议问题逐点回答](rebench/20261206/08逐点回答.md)
然后[记忆模块配置与性能详解](rebench/20261206/09_记忆模块配置与性能详解.md)有具体的对应
其他的按需看



# M3-Agent 四视频全流程补测

本仓库候选内容用于阅读和核查2026-12-06至07日的四视频补测，以及后续Prefill、Whisper参数和计算量补核验。这里只整理已有数据，未重新运行模型；按筛选清单纳入版本控制，未包含完整原始归档。

## 建议阅读顺序

1. [会议问题逐点回答](rebench/20261206/08逐点回答.md)：先看记忆构建、文件形态与检索流程。
2. [记忆模块配置与性能详解](rebench/20261206/09_记忆模块配置与性能详解.md)：模型/Prompt、时延、计算量；末尾第12节为796逐模块真实输入输出。
3. [全流程结果汇总](rebench/20261206/00_补测汇总.md)、[指标覆盖与缺测](rebench/20261206/metrics_coverage.md)：判断哪些结论有证据、哪些仍缺测。
4. [文件筛选说明](selection/文件筛选说明.md)：了解本仓库纳入、排除的内容及原因。

## 实验结果与边界

- 四视频从原片重新构建，635/635片段完成；45道主问答与10道无记忆对照全部产出。
- 主选择题28/35（80%）；电影10道简答待人工评分。电影选择题有记忆与无记忆均10/10，不能仅凭该成绩证明记忆提升。
- 每视频完整运行n=1；正式时延与重型FLOPs分析分开。支持算子FLOPs、理论形状估算和未知范围分别说明，不声称完整系统FLOPs。
- 独立Prefill为4个正式首片段×3次有效测量，合并约7,877 Token/s，不是全片平均。
- 详细数值以选入的原始summary、规范评分和补核验JSON为准；图更新、ASR、检索等耗时均注明计时边界，嵌套项不能简单相加。

## 目录

```text
rebench/20261206/
  00–09*.md                  当前报告，保留原文件内容
  experiments/              四视频分报告
  plots/                    阶段、调用时延和资源图
  sources/server_snapshot/  精选配置、统计、逐题答案/轨迹、图结构和首片段样例
  sources/suite/code/       正式测量、统计与独立分析代码
  sources/suite/before/     原部署相关源码/配置快照
  sources/suite/profiler/   小体积算子/理论分析证据（无原始日志）
  sources/model_metadata/   模型配置，无权重
  implementation/           后续独立补测与核验脚本
selection/                  文件清单、SHA256和排除说明
tools/verify_review.py      离线检查候选文件哈希、JSON与报告链接
```

## 怎么核查

在仓库根运行 `python -X utf8 tools/verify_review.py`，只读取文件，不加载模型、不连服务器、不调用付费API。

报告中的`mmagent/...`、`m3_repro/...`和`output/...`路径以原服务器`m3-agent-repro/`为根，不是本仓库根。对应的选入证据位于`rebench/20261206/sources/server_snapshot/`或`sources/suite/`；未选入的大文件位置及SHA见`large_server_artifacts.json`。报告里的服务器路径以文本保留，方便回到原环境核对。

Git通过`.gitattributes`保留选入文件的原始字节和换行，便于跨平台核验清单中的SHA256。
