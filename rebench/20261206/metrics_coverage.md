# 指标覆盖清单

状态：最终交付。四视频正式执行与独立分析均已完成，实际数据列和下方验收状态已更新。预检、计时对照和正式实验分别保存，预检数据不作为正式结果。

通用方案建议至少三次重复；本次按明确授权执行每视频一次（n=1/video）。完整运行间方差、单卡加速比和并行效率不测。用户后续授权 0/1 空闲时加入第二组，两组各自串行；并发时间线单列，不将并发总窗口与四视频累计执行时间混用。

|指标|实现或缺测分类|字段、来源与统计边界|预检验证|正式实际数据|
|---|---|---|---|---|
|输入来源与全片覆盖|已有实现，可离线复核|environment_audit.json：ffprobe、素材 SHA、字节数；正式 input_manifest、各阶段 progress；源片 0 秒起，真实末段|四片核验为 120/119/110/286 段|已有正式数据；来源及样本数见逐视频summary/原始事件|
|代码、Prompt、模型来源|已有实现＋新增快照|frozen.json、overlay_manifest、asset_audit；commit 与实际源码 SHA 分开；Prompt 文本 SHA 与文件 SHA 分开|原修改已备份；实际权重核验另存|已有正式数据；来源及样本数见逐视频summary/原始事件|
|设备、精度与线程|已有配置＋新增运行事件|config.json、random_state、ASR dtype、ONNX providers、embedding_batch；BF16 记忆、FP32 对齐不混称 FP16|真实 ASR 与 Embedding 已验证|已有正式数据；来源及样本数见逐视频summary/原始事件|
|标识和进程关系|新增埋点|suite/experiment/run/session/unit/attempt/span/parent/call/request/event；API provider ID 单列；子进程继承上下文|嵌套、重试、线程、多进程测试通过|已有正式数据；来源及样本数见逐视频summary/原始事件|
|严格 JSON 与采集故障|新增埋点|UTF-8、allow_nan=False；分 PID 事件文件；event_id 去重；采集故障标记 incomplete，不改变业务|并发、写入故障、Token 回调故障测试通过|已有正式数据；来源及样本数见逐视频summary/原始事件|
|完成率、失败与重试|可离线推导|progress、policy、accepted、pipeline/terminal；唯一片段与尝试分开，成功/最终失败/中止/未开始计数守恒|恢复规则与断点测试通过|已有正式数据；来源及样本数见逐视频summary/原始事件|
|基础与恢复成功率、JSON 率|新增策略事件＋离线推导|baseline 全片段先执行；仅循环或结构错误触发两级重试；accepted/returned 与唯一单元分别统计|旧 clip 32 特判已隔离，真实 LVBench 960–990 秒通过基础策略|已有正式数据；来源及样本数见逐视频summary/原始事件|
|切片与音频准备时间|已有外层＋新增子调用|video_prepare、video_reencode、audio_export，均含对应 I/O；不是神经网络时间|四个真实片段重新切片成功|已有正式数据；来源及样本数见逐视频summary/原始事件|
|抽帧、媒体解码|已有＋新增|video_decode、media_frame_sampling、sampled_frames；人脸 5 FPS；Qwen 网格实际值另存|真实路径运行通过|已有正式数据；来源及样本数见逐视频summary/原始事件|
|Whisper/VAD/对齐|新增子模块|frontend_vad、silero_vad、whisper_encoder、whisper_beam_decode、consume、wav2vec2_alignment；惰性 segments 消费完才结束|真实 ASR 子模块验证通过|已有正式数据；来源及样本数见逐视频summary/原始事件|
|pyannote 与词分配|新增子模块|pipeline、component_forward（实际 dtype/形状）、clustering、word_speaker_assignment；嵌套时间不可相加|真实说话人流水线验证通过|已有正式数据；来源及样本数见逐视频summary/原始事件|
|声纹切分与前向|新增子模块|voice_audio_split/decode、FBank、voice_forward、complete；同步仅在完整声纹前向边界|真实 192 维输出验证通过|已有正式数据；来源及样本数见逐视频summary/原始事件|
|人脸各实际模型与聚类|新增子模块|face_onnx_forward：检测、识别、2D/3D 关键点、年龄性别，实际输入形状/ORT 线程/provider；face_clustering|真实五模型路径、线程上下文与多人脸样本通过|已有正式数据；来源及样本数见逐视频summary/原始事件|
|身份匹配、缓存、图更新与保存|已有＋新增|voice/face_identity_search、memory_cache_access、checkpoint_reuse、graph_update、checkpoint_save、graph_inspection；本轮恢复可追溯|四个预检图可加载，向量来源可验证|已有正式数据；来源及样本数见逐视频summary/原始事件|
|模型加载与多模态输入准备|已有＋新增|memory_model_load；prompt_format、multimodal_decode、processor、input_preparation/H2D；加载时间与已加载请求时间分开|四个真实请求通过|已有正式数据；来源及样本数见逐视频summary/原始事件|
|音频/视觉/Prefill/Decode 边界|新增轻量前向钩子|memory_forward_components：真实形状、调用数、CPU 提交累计与逐设备 CUDA 流边界区间；两卡和嵌套区间不相加|真实四类边界落盘；不用重型 profiler|已有正式数据；来源及样本数见逐视频summary/原始事件|
|文本解码器 Prefill 输入 Token/s|独立小样本已补测；正式全片仍缺测|补测在解码器前向前后同步双GPU，以墙钟耗时计算；包括边界内调度/传输，不冒称纯CUDA内核时间|空KV缓存、重复输出一致、正式输入签名及Token数核验通过；不以输入Token/TTFT替代|4片段×3次有效重复：合并7,877.38 Token/s；详见[补测报告](07_Prefill小样本补测.md)，不倒填全片数据|
|本地 TTFT/TPOT/输出吞吐|新增 Token streamer|t_request/generate/first/last/return；初始 Prompt 排除；逐原始 Token 计数，实际 EOS 计入；TPOT=(last-first)/(N-1)|四个真实请求 Token 与返回 ID 数一致；异常回调不伪造时延|已有正式数据；来源及样本数见逐视频summary/原始事件|
|时延分布与冷热启动|可离线推导|最近秩法 P50/P95，附 n；基础/恢复/失败/返回/首次/常驻可筛选；加权 TPOT 分母为后续 Token 数|四片预检；ABBA 常驻对照各两次|已有正式数据；来源及样本数见逐视频summary/原始事件|
|本地 Token 与 ASR Token|已有＋新增|记忆 input_ids/生成 ID；ASR 选中 segment Token（非全部 beam 工作）；Embedding 文档/查询分列，有效 Token 与 padding 形状|真实记录存在；不同 tokenizer 不拼总量|已有正式数据；来源及样本数见逐视频summary/原始事件|
|API usage、重试与费用|已有客户端＋新增标识|逐物理请求 usage、返回模型、provider ID；缓存/推理 Token 按 usage 子项解释，不重复加；失败未知用量 null|假客户端重试与去重测试通过；真实付费问答待正式图|已有正式数据；来源及样本数见逐视频summary/原始事件|
|API 流式 TTFT|本轮未测|保留既有非流式客户端；不为此重复付费问答；不以本地 TTFT 替代|null/not_recorded|未测/not_recorded|
|API 费用|条件性缺测|无账单或可靠版本化计价表，费用 null/unavailable；本地 Token 不计 API 费|明确缺测，不阻塞建图|条件性缺测：null/unavailable|
|CPU/RSS/PSS、GPU、Torch 显存|新增 5 秒采样＋已有峰值|resources.jsonl 记录实际时间和进程树、模型与预留 PID；整卡峰值为采样峰值，平均利用率时间加权；RSS 共享页可能重复|真实进程树与整卡采样已运行|已采样；完整性=True|
|吞吐、RTF、FPS、媒体归一化|可离线推导|成功唯一单元/明确窗口；RTF 分 Prepare/Preprocess/Memorize/建图全流程；实际唯一采样帧按阶段去重；各类 Token 每媒体分钟分列|分母规则冻结；未知为 null|已有正式数据；来源及样本数见逐视频summary/原始事件|
|问答 Accuracy 与未答/非法/超时|已有评分规则＋新隔离结果|45 条主问答、10 条无记忆对照；选择题固定选项比较；加权总 Accuracy 与视频等权平均分开|题集与旧入口已定位，不将答案放入输入|已有正式数据；来源及样本数见逐视频summary/原始事件|
|简答、ASR/身份/语义质量|条件性缺测|肖申克 10 简答待人工评审；WER/DER/人脸 P/R/语义准确率缺独立标注，null|不把 JSON 结构成功当语义准确|简答待人工；WER/DER/身份/语义无标注，未测|
|检索逐轮证据与工具计数|新增排名事件＋已有 trace|query、候选范围、节点排名/分数、clip 分数与回填文本；Search/Answer/其他、空检索与唯一片段数|不改 topk、阈值或检索算法；控制流程单测通过|已有正式数据；来源及样本数见逐视频summary/原始事件|
|Hit@K、Recall@K、MRR|有标注时离线推导|LVBench time_reference 映射至正时间重叠片段，K=1/2/5；逐轮排名与累计并集分开；无相关项标注视频 null|原题时间标注存在，映射规则已定义|已有正式数据；来源及样本数见逐视频summary/原始事件|
|图节点、边、孤立点与文件|新增重载检查器|各节点类型、方向条目与去重无向边、正权有效边孤立率、向量维度/数量、SHA/字节数/checkpoint、来源签名|四个预检图重载检查通过|最终结构/重载已核验；原始最终保存独立时长及完整增长曲线未测|
|FLOPs/算子分析|独立阶段已执行，部分后端未覆盖|1 MAC=2 FLOPs；实际形状与次数；PyTorch/ONNX/CTranslate2 后端分别说明覆盖；算子结果、理论估算、未覆盖分列|正式计时未启用重型 profiler|独立分析已执行；支持算子/理论量/未覆盖分列，不是完整系统FLOPs|
|可重建统计与报告|新增聚合器|summarize_suite.py 从原始分进程事件与 pipeline/resource/score/graph 文件生成；不将规范汇总再次累加|并发去重、未知值和最近秩测试通过；正式事件待生成|已有正式数据；来源及样本数见逐视频summary/原始事件|

必测项若最终无数据，将在同一清单标为“未完成/数据不完整”；不会用“全部完成”覆盖缺测。FLOPs 后端不支持及依赖标注的指标保留明确技术缺口。

## 最终验收状态

正式执行验收：True；635段、45主问答与10对照的计数见verification.json。
核心原始采集完整性：True。不宣称全部指标完整；最终保存独立时长、完整图增长曲线、正式全片严格同步Prefill吞吐等未测细项及条件性缺测已列明。后续Prefill小样本已单独补测，见下文。
原始失败/未知用量和未闭合span按实际保留；如果监控完整性为False，应以对应视频summary和sampling_errors判定缺口。

## Prefill后续小样本补测（2026-12-07）

已补测4个正式首片段×3次有效重复，采用前后双GPU同步的解码器前向墙钟计时。该小样本指标已测；原正式全片严格同步Prefill计时仍未采集，纯CUDA内核耗时不作声称。结果与统计边界见[07_Prefill小样本补测.md](07_Prefill小样本补测.md)。
