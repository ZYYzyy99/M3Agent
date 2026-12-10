# 模块配置与 Prompt

部署副本基础 commit：`0e3e41939bd8a0b66d756e7b7eb8d5fe9992da5c`。实际修改及测量 overlay 的逐文件 SHA 见 [冻结快照](sources/suite/frozen.json)。原部署源码未覆盖。
记忆权重：`ByteDance-Seed/M3-Agent-Memorization`，revision `01480de764d07144bc4716c5610ef97684a27b58`；49项资产当前哈希核验结果见 [asset_audit.json](sources/suite/asset_audit.json)。

|模块|冻结配置与边界|
|---|---|
|准备|原片0秒起，30秒片段，末段真实长度；H.264 CRF18/veryfast、AAC、2编码线程；16kHz单声道WAV准备成本计入|
|人脸|5 FPS；InsightFace buffalo_l；ORT CPU；检测、识别、2D/3D关键点、年龄性别均按实际启用记录；会话intra=2、inter=1|
|ASR|faster-whisper-large-v3 CUDA FP16、英语、beam5；Silero VAD为CPU ONNX路径；wav2vec2-base-960h对齐和pyannote community-1按实机记录为FP32；选中片段Token不代表全部beam工作|
|声纹|ERes2NetV2、80维FBank、192维输出、FP32；保留短语音过滤与0.6跨片段匹配阈值|
|记忆|原Thinker；BF16、两卡balanced、FA2、batch1；do_sample=True、temperature=1e-6、max_new_tokens4096；保留末位置词表投影；原声始终启用|
|视频采样|Qwen工具默认约2 FPS；实际video_grid_thw和处理器输入形状逐尝试记录；与人脸5 FPS分开|
|文本向量|Qwen3-Embedding-0.6B，CPU FP32，1024维，batch上限4、4线程、max_length8192；最后有效Token池化、L2归一化|
|控制|请求deepseek-flash；thinking enabled，reasoning_effort low；最多5轮、max_tokens4096；实际返回模型与usage逐请求保存|
|图与检索|原身份/图更新语义；NumPy/sklearn余弦，通常top-2片段、阈值0.5；character id特殊分支为节点检索；没有额外reranker|

随机种子42；记录Python/NumPy/PyTorch线程与TF32状态。GPU内核、线程执行次序、远端推理仍可能非确定。低温采样没有改为greedy。完整环境见各视频config及独立分析环境记录。

## 统一恢复策略

版本 `memory-repetition-recovery-rebench-v3`：所有片段先基础策略，只有持续Token循环或JSON/结构失败后才进入一级、二级有限恢复。一级 penalty1.05、仅生成区20-gram去重；二级 penalty1.1、temperature0.2、top_p0.9。旧clip_id=32直接跳过基础策略的特判已隔离。基础、恢复、最终失败与进程重试分别统计；不去原声、不截断坏文本、不手工补JSON。

## 记忆 Prompt 原文

````text
You will be given a video and a set of character features. Each feature is either a face (represented by a video frame with a bounding box) or a voice (represented by one or more speech segments, each with MM:SS start and end times, and transcript content). Each feature has a unique ID enclosed in angle brackets. Some features may belong to the same character.

Your task consists of two parts:
1.	Video Description:
Generate a detailed and cohesive description of the current video clip. Use the provided feature IDs as references to characters (when applicable). Your description should cover all observable and inferable events. Each description should focus on a single atomic event or fact.
2.	High-Level Conclusions:
Generate high-level reasoning-based conclusions that go beyond surface-level observations. Use logical inference to identify character intentions, relationships, and identities. If a face and a voice feature refer to the same character, indicate it using this exact format: Equivalence: <face_x>, <voice_y>

Output Format:
Your output must be a JSON object with the following structure:

{
	"video_description": [
		"...",  // each string is one atomic event description
		"..."
	],
	"high_level_conclusions": [
		"...",  // each string is one high-level inference or identity resolution
		"Equivalence: <face_1>, <voice_2>"
	]
}

Please only return the valid JSON object, without any additional explanation or formatting.
````
Prompt文本 SHA256：`75dd3021b9dc951e6b6f8c158f006eeafbc302045ad4bdce7b10ce44b3b687dc`。输入仍为当前视频及原声、人脸参考图/ID，以及带voice ID和时间的转写。身份数值向量用于匹配，不直接冒作Prompt中的图片或台词。

## 规模的不同口径

|已加载模块|nn.Module参数元素|requires_grad元素|buffer元素|dtype元素分布|
|---|---:|---:|---:|---|
|asr/wav2vec2_alignment|94,396,320|94,396,320|0|{'torch.float32': 94396320}|
|asr/pyannote_segmentation|1,473,265|1,473,265|250|{'torch.float32': 1473265}|
|asr/pyannote_embedding|6,634,336|6,634,336|8,548|{'torch.float32': 6634336}|
|document/embedding_document|595,776,512|595,776,512|64|{'torch.float32': 595776512}|
|query/embedding_query|595,776,512|595,776,512|64|{'torch.float32': 595776512}|
|memory/visual|676,550,144|676,550,144|20|{'torch.bfloat16': 676550144}|
|memory/audio|639,647,232|639,647,232|1,920,000|{'torch.bfloat16': 639647232}|
|memory/text|7,070,619,136|7,070,619,136|1,856|{'torch.bfloat16': 7070619136}|
|memory/lm_head|544,997,376|544,997,376|0|{'torch.bfloat16': 544997376}|
|voice/eres2netv2|17,859,632|17,859,632|37,113|{'torch.float32': 17859632}|

requires_grad列只是独立核验时的参数标志，图更新并非神经网络在线训练；同一Embedding模型文档/查询两行不能相加为两个模型。

|权重资产|文件字节数|checkpoint张量元素或ONNX初始化器元素|口径|
|---|---:|---:|---|
|M3 Thinker checkpoint|17,863,778,600|8,931,813,888|checkpoint存储张量元素，可能含buffer，不等同可训练参数|
|Qwen3 Embedding checkpoint|1,191,586,416|595,776,512|checkpoint存储张量元素，可能含buffer，不等同可训练参数|
|Wav2Vec2 checkpoint|377,607,901|94,395,552|checkpoint存储张量元素，可能含buffer，不等同可训练参数|
|faster-whisper-large-v3 model.bin|3,087,284,237|1,543,613,451|CT2实际存储元素含配置与补零；对应原架构参数1,543,490,560（共享去重、含冻结位置编码），详见下文|
|1k3d68.onnx|143,607,619|35,892,921|ONNX初始化器（含常量），非精确可训练参数|
|2d106det.onnx|5,030,888|1,252,566|ONNX初始化器（含常量），非精确可训练参数|
|det_10g.onnx|16,923,827|4,225,835|ONNX初始化器（含常量），非精确可训练参数|
|genderage.onnx|1,322,532|325,141|ONNX初始化器（含常量），非精确可训练参数|
|w600k_r50.onnx|174,383,860|43,590,976|ONNX初始化器（含常量），非精确可训练参数|

控制API未公开本轮实际执行架构/参数与算子，保持未知。文件字节数不等于参数量、显存或FLOPs。

ASR实际归一化音频以其缓存SHA及独立重建核验为准；Prepare导出的WAV成本单列，没有借此省略原流程的音频处理。

GPU/驱动现场记录：

```text
index, uuid, name, driver_version, memory.total [MiB]
0, GPU-e4296004-8716-2dca-8612-875d0cdf33c9, NVIDIA GeForce RTX 4090, 595.112.07, 24564 MiB
1, GPU-13493042-9061-84d1-d20d-27dbab70672c, NVIDIA GeForce RTX 4090, 595.112.07, 24564 MiB
2, GPU-d7ce969b-ef5d-46ee-0137-55f2412435cc, NVIDIA GeForce RTX 4090, 595.112.07, 24564 MiB
3, GPU-82cd5a7f-7a07-fd45-6081-1d6aa2191dab, NVIDIA GeForce RTX 4090, 595.112.07, 24564 MiB
```

主环境版本：`{"torch": "2.6.0+cu124", "transformers": "4.50.0.dev0", "numpy": "1.26.4", "qwen-omni-utils": "0.0.4", "openai": "2.54.0", "flash-attn": "2.7.4.post1", "onnxruntime": "1.22.1", "insightface": "0.7.3", "moviepy": "2.1.2", "psutil": "7.2.2"}`。独立WhisperX/Embedding环境版本见各分析environment记录。


## 2026-12-08 Whisper参数补核验

已直接解析本轮实际CT2权重，核验对应架构参数量为**1,543,490,560（约1.54349B）**。编码器32层、解码器32层，hidden1280，注意力头20/20，FFN5120，Mel128。模型输出头与词Embedding共享去重；冻结编码器位置编码1,920,000元素计入该参数量。CT2另有122,880个融合时补入的全零K-bias元素，不作原模型独立参数。未重跑ASR，未占用GPU。

[方法与架构详解](09_记忆模块配置与性能详解.md) · [完整张量与转换证据](sources/whisper-parameter-audit-20261208/tensor_inventory.json)。本次补核验只解决参数数量，不声称补齐CTranslate2完整FLOPs。
