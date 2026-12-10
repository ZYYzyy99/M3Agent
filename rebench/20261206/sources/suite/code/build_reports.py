"""Build the requested Markdown delivery from actual machine records."""
import ast
import collections
import datetime
import json
import math
from pathlib import Path
import sys
from rebench_common import ROOT,BASE,save,sha,now

VIDEOS=('796','830','lvbench','shawshank')
LABEL={'796':'VideoMME 796','830':'VideoMME 830','lvbench':'LVBench Maury','shawshank':'肖申克完整电影'}


def read(path,default=None):return json.loads(Path(path).read_text()) if Path(path).exists() else default


def percent(value):return 'null' if value is None else f'{100*value:.2f}%'


def num(value,digits=3):return 'null' if value is None else f'{value:,.{digits}f}'


def hms(seconds):
    if seconds is None:return 'null'
    value=round(seconds);return f'{value//3600:02}:{value%3600//60:02}:{value%60:02}'


def bj(value):return datetime.datetime.fromisoformat(value).astimezone(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def source(video,name):return 'sources/server_snapshot/output/experiment_results/m3-rebench-20261206-'+video+'/run-001/'+name


def write(name,text):
    path=BASE/'reports'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text+'\n',encoding='utf-8')


def main():
    data={v:read(ROOT/'output/experiment_results'/('m3-rebench-20261206-'+v)/'run-001/summary.json') for v in VIDEOS}
    assert all(s and s['status']=='complete' for s in data.values())
    cfg={v:read(ROOT/'output/experiment_results'/('m3-rebench-20261206-'+v)/'run-001/config.json') for v in VIDEOS}
    quality={v:read(ROOT/'output/experiment_results'/('m3-rebench-20261206-'+v)/'run-001/qa/scores_canonical.json') for v in VIDEOS}
    nominal={v:read(ROOT/'output/experiment_results'/('m3-rebench-20261206-'+v)/'run-001/qa_nomemory/scores_canonical.json') for v in VIDEOS}
    total_clips=sum(s['counts']['successful_unique'] for s in data.values());planned=sum(s['counts']['planned'] for s in data.values())
    main_answers=sum(q['planned'] for q in quality.values());valid_answers=sum(q['valid'] for q in quality.values())
    mcq_n=sum(q['mcq_planned'] for q in quality.values());correct=sum(q['mcq_correct'] for q in quality.values())
    actual=sum(s['pipeline_execution_seconds'] for s in data.values());ingest=sum(s['ingest_execution_seconds'] for s in data.values())
    formal=read(BASE/'formal_started.json');ends=[]
    for v in VIDEOS:
        terminal=read(ROOT/'output/experiment_results'/('m3-rebench-20261206-'+v)/'run-001/terminal.json');ends.append(terminal['end_time_utc'])
    last=max(ends);window=(datetime.datetime.fromisoformat(last)-datetime.datetime.fromisoformat(formal['utc'])).total_seconds()
    group_count=len({s['gpu_group'] for s in data.values()})
    schedule='两组并发的正式日程窗口' if group_count>1 else '四视频顺序执行的正式日程窗口'
    overview=['# 四视频全流程补测汇总','',f'四个视频从原片重新执行，正式完成 {total_clips}/{planned} 个唯一片段。主问答 {main_answers} 条，结构有效 {valid_answers} 条；无记忆对照 {nominal["shawshank"]["planned"]} 条。',
              f'正式窗口：北京时间 {bj(formal["utc"])} 至 {bj(last)}。每视频完整运行 n=1。',
              f'四视频外层实际执行累计 {hms(actual)}；其中建图全流程累计 {hms(ingest)}。{schedule}为 {hms(window)}，不能与执行累计混用。预检、诊断和独立 FLOPs 分析不在正式成本中。','',
              '|视频|唯一完成片段|GPU组|建图全流程|选择题|有效主回答/计划|','|---|---:|---|---:|---:|---:|']
    for v,s in data.items():
        q=quality[v];overview.append(f'|[{LABEL[v]}](experiments/{v}.md)|{s["counts"]["successful_unique"]}/{s["counts"]["planned"]}|{s["gpu_group"]}|{hms(s["ingest_execution_seconds"])}|{q["mcq_correct"]}/{q["mcq_planned"]} ({percent(q["accuracy"])})|{q["valid"]}/{q["planned"]}|')
    equal=sum(q['accuracy'] for q in quality.values())/4
    overview += ['',f'主问答选择题按题数加权 Accuracy：{correct}/{mcq_n} = {percent(correct/mcq_n)}；四视频选择题等权平均：{percent(equal)}。电影 10 道简答未人工评分，不进入这两个 Accuracy 分母。',
                 f'肖申克无记忆对照：{nominal["shawshank"]["mcq_correct"]}/10。电影题存在常识/先验作答可能，不能仅凭高分证明记忆有效。',
                 '', '数据与边界详见：', '',
                 '- [模块配置与完整 Prompt](01_模块配置与Prompt.md)',
                 '- [时延、TTFT、TPOT 与用量](02_时延_TTFT_TPOT_Token.md)',
                 '- [独立计算量与覆盖缺口](03_计算量分析与覆盖范围.md)',
                 '- [记忆图、文件与重载](04_记忆文件与图结构.md)',
                 '- [逐题回答与检索证据](05_检索流程与逐题结果.md)',
                 '- [历史对照与异常缺测](06_历史对照_异常与缺测.md)',
                 '- [逐项覆盖清单](metrics_coverage.md)',
                 '- [机器核验记录](verification.json)',
                 '', 'API 费用没有可靠账单或版本化计价依据，保持 null；本地 Token 不作 API 费用。FLOPs 的算子统计、理论估算和未覆盖部分分别标注，不提供伪造的完整系统实测 FLOPs。']
    write('00_补测汇总.md','\n'.join(overview))
    c=cfg['796'];assets=read(BASE/'asset_audit.json');frozen=read(BASE/'frozen.json')
    config=['# 模块配置与 Prompt','',f'部署副本基础 commit：`{frozen["code_commit"]}`。实际修改及测量 overlay 的逐文件 SHA 见 [冻结快照](sources/suite/frozen.json)。原部署源码未覆盖。',
            f'记忆权重：`{assets["memory_repository"]}`，revision `{assets["memory_revision"]}`；49项资产当前哈希核验结果见 [asset_audit.json](sources/suite/asset_audit.json)。',
            '', '|模块|冻结配置与边界|','|---|---|',
            '|准备|原片0秒起，30秒片段，末段真实长度；H.264 CRF18/veryfast、AAC、2编码线程；16kHz单声道WAV准备成本计入|',
            '|人脸|5 FPS；InsightFace buffalo_l；ORT CPU；检测、识别、2D/3D关键点、年龄性别均按实际启用记录；会话intra=2、inter=1|',
            '|ASR|faster-whisper-large-v3 CUDA FP16、英语、beam5；Silero VAD为CPU ONNX路径；wav2vec2-base-960h对齐和pyannote community-1按实机记录为FP32；选中片段Token不代表全部beam工作|',
            '|声纹|ERes2NetV2、80维FBank、192维输出、FP32；保留短语音过滤与0.6跨片段匹配阈值|',
            '|记忆|原Thinker；BF16、两卡balanced、FA2、batch1；do_sample=True、temperature=1e-6、max_new_tokens4096；保留末位置词表投影；原声始终启用|',
            '|视频采样|Qwen工具默认约2 FPS；实际video_grid_thw和处理器输入形状逐尝试记录；与人脸5 FPS分开|',
            '|文本向量|Qwen3-Embedding-0.6B，CPU FP32，1024维，batch上限4、4线程、max_length8192；最后有效Token池化、L2归一化|',
            '|控制|请求deepseek-flash；thinking enabled，reasoning_effort low；最多5轮、max_tokens4096；实际返回模型与usage逐请求保存|',
            '|图与检索|原身份/图更新语义；NumPy/sklearn余弦，通常top-2片段、阈值0.5；character id特殊分支为节点检索；没有额外reranker|',
            '', '随机种子42；记录Python/NumPy/PyTorch线程与TF32状态。GPU内核、线程执行次序、远端推理仍可能非确定。低温采样没有改为greedy。完整环境见各视频config及独立分析环境记录。',
            '', '## 统一恢复策略', '',
            '版本 `memory-repetition-recovery-rebench-v3`：所有片段先基础策略，只有持续Token循环或JSON/结构失败后才进入一级、二级有限恢复。一级 penalty1.05、仅生成区20-gram去重；二级 penalty1.1、temperature0.2、top_p0.9。旧clip_id=32直接跳过基础策略的特判已隔离。基础、恢复、最终失败与进程重试分别统计；不去原声、不截断坏文本、不手工补JSON。',
            '', '## 记忆 Prompt 原文', '', '````text', c['memory_prompt_text'], '````',
            f'Prompt文本 SHA256：`{c["memory_prompt_sha256"]}`。输入仍为当前视频及原声、人脸参考图/ID，以及带voice ID和时间的转写。身份数值向量用于匹配，不直接冒作Prompt中的图片或台词。']
    config += ['', '## 规模的不同口径', '', '|已加载模块|nn.Module参数元素|requires_grad元素|buffer元素|dtype元素分布|','|---|---:|---:|---:|---|']
    for path in sorted((BASE/'profiler').rglob('module_inventory.json')):
        for name,model in read(path,{}).items():
            config.append(f'|{path.parent.name}/{name}|{model["parameter_elements"]:,}|{model["requires_grad_parameter_elements"]:,}|{model["buffer_elements"]:,}|{model["parameter_dtype_elements"]}|')
    config += ['', 'requires_grad列只是独立核验时的参数标志，图更新并非神经网络在线训练；同一Embedding模型文档/查询两行不能相加为两个模型。',
               '', '|权重资产|文件字节数|checkpoint张量元素或ONNX初始化器元素|口径|','|---|---:|---:|---|']
    for label,needle in [('M3 Thinker checkpoint','M3-Agent-Memorization'),('Qwen3 Embedding checkpoint','Qwen3-Embedding-0.6B'),('Wav2Vec2 checkpoint','wav2vec2-base-960h')]:
        group=[r for r in assets['files'] if needle in r['path'] and r.get('tensors')]
        if group:config.append(f'|{label}|{sum(r["bytes"] for r in group):,}|{sum(r["tensors"]["checkpoint_tensor_elements"] for r in group):,}|checkpoint存储张量元素，可能含buffer，不等同可训练参数|')
    for row in assets['files']:
        if row.get('onnx_initializer_elements') is not None:config.append(f'|{Path(row["path"]).name}|{row["bytes"]:,}|{row["onnx_initializer_elements"]:,}|ONNX初始化器（含常量），非精确可训练参数|')
        elif row['path'].endswith('/faster-whisper-large-v3/model.bin'):config.append(f'|faster-whisper-large-v3 model.bin|{row["bytes"]:,}|null|CTranslate2权重；本轮未从二进制解析精确参数数|')
    config += ['', '控制API未公开本轮实际执行架构/参数与算子，保持未知。文件字节数不等于参数量、显存或FLOPs。',
               '', 'ASR实际归一化音频以其缓存SHA及独立重建核验为准；Prepare导出的WAV成本单列，没有借此省略原流程的音频处理。',
               '', 'GPU/驱动现场记录：', '', '```text', c['gpu_driver'].strip(), '```',
               '', '主环境版本：`'+json.dumps(c['packages'],ensure_ascii=False)+'`。独立WhisperX/Embedding环境版本见各分析environment记录。']
    write('01_模块配置与Prompt.md','\n'.join(config))
    timings=['# 时延、TTFT、TPOT 与 Token','', '外层阶段是实际启动至退出的完整区间，包含加载、I/O、失败和重试。模块/线程累计工作可能重叠，不能再次加到外层总时长。模型加载、请求输入准备与生成边界分别记录。',
             '', '|视频|Prepare|Preprocess|Memorize|重载|主QA|无记忆QA|','|---|---:|---:|---:|---:|---:|---:|']
    for v,s in data.items():
        p=s['outer_stage_execution_seconds'];timings.append('|'+LABEL[v]+'|'+'|'.join(hms(p.get(k)) for k in ('prepare','preprocess','memorize','reload','qa','qa_nomemory'))+'|')
    timings += ['', '## 常驻调用分布', '', '|视频|请求n/TPOT有效n|TTFT request P50/P95 秒|TTFT model P50/P95 秒|TPOT P50/P95 秒|全有效尝试Token加权TPOT 秒|','|---|---:|---|---|---|---:|']
    for v,s in data.items():
        d=s['memory_latency']['resident'];pair=lambda k:num(d[k]['p50'])+' / '+num(d[k]['p95'])
        timings.append(f'|{LABEL[v]}|{d["seconds"]["n"]}/{d["tpot_s"]["n"]}|{pair("ttft_request_s")}|{pair("ttft_model_s")}|{pair("tpot_s")}|{num(s["weighted_tpot_s"],6)}|')
    timings += ['', 'TTFT_request=t_first−t_request；TTFT_model=t_first−t_generate；TPOT=(t_last−t_first)/(N_output−1)。原始生成ID与实际观测到的EOS计入；初次Prompt回传不计输出。首末边界为主机可观测时间，包含回调/D2H开销。TTFT_model可能包含音视频编码与Prefill，不等于纯文本Prefill。',
                'P50/P95采用最近秩ceil(p*n)。常驻表包含返回失败JSON及恢复等实际尝试；成功结构、基础、恢复、失败、首次调用的可筛选分布在summary.json。每视频只有一个完整运行，不是完整运行间方差；少量冷启动样本不作稳定P95承诺。',
                '', '## 本地与API用量', '', '|视频|记忆已知输入Token|记忆已知输出Token|记忆重试|API物理请求|API已知输入/输出Token|建图RTF|','|---|---:|---:|---:|---:|---|---:|']
    for v,s in data.items():
        u=s['api_usage'];timings.append(f'|{LABEL[v]}|{s["memory_local_tokens"]["input_tokens"]["known_sum"]}|{s["memory_local_tokens"]["output_tokens"]["known_sum"]}|{s["memory_retry_count"]}|{s["api_requests"]}|{u["prompt_tokens"]["known_sum"]} / {u["completion_tokens"]["known_sum"]}|{num(s["ingest_rtf"],5)}|')
    timings += ['', '记忆、Embedding文档/查询、ASR选中segment与API usage分别汇总，不拼成同一Tokenizer总量。表中API含电影对照，summary的api_usage_by_condition另列memory/no_memory；对应时延亦已分列。API缓存与reasoning子项不重复加到总量；失败未知用量保留null与unknown_requests。费用为null。',
                'ASR最终返回用量与逐尝试诊断用量是两种视图，不相加。完整每分钟媒体归一化、分阶段RTF、唯一帧吞吐见每视频summary；分母为原片唯一媒体时长。',
                '', '## 资源', '', '|视频|模型进程GPU采样峰值 MiB（逐卡）|Torch allocated峰值字节|进程树RSS采样峰值GiB|监控完整|','|---|---|---|---:|---|']
    for v,s in data.items():timings.append(f'|{LABEL[v]}|{s["model_process_gpu_sampled_peak_mib"]}|{s["pytorch_peaks"]["peak_allocated_bytes"]}|{num(s["process_tree_rss_sampled_peak_bytes"]/2**30) if s["process_tree_rss_sampled_peak_bytes"] is not None else "null"}|{s["monitoring_complete"]}|')
    timings += ['', '资源默认5秒采样，实际时间戳与采样错误均保留。GPU平均利用率按实际间隔加权，整卡峰值为采样峰值；约22GiB预留与模型进程需求分开。Torch峰值仅覆盖其运行时，不代表捕获了CTranslate2/ORT全部分配。RSS求和可能重复共享页，不能当独占物理内存；PSS另列。',
                '', '![阶段实际执行累计](plots/stages.png)', '', '![记忆调用耗时分布](plots/memory_calls.png)']
    write('02_时延_TTFT_TPOT_Token.md','\n'.join(timings))
    flops=['# 独立计算量分析与覆盖范围','', '全部重型分析在四视频正式阶段结束后执行，使用原模型/精度和来自正式运行的实际输入。1 MAC=2 FLOPs；独立分析的时间、资源和Token不并入正式成本。',
           'PyTorch profiler非零FLOPs为其支持算子的分析值；FlashAttention/融合/非PyTorch后端不能因此自动完整覆盖。注意力形状估算、ONNX理论算子计数与正文实际时延分开，不以峰值算力×时长、显存或参数量冒充FLOPs。',
           '', '|代表前向|支持算子的FLOPs|真实输入形状|','|---|---:|---|']
    for path in sorted((BASE/'profiler').rglob('*.operators.json')):
        p=read(path);flops.append(f'|{path.parent.name}/{p["phase"]}|{p["supported_operator_flops"]:,}|`{p["shapes"]}`|')
    flops += ['', '上述为代表前向的受支持部分，不是完整系统FLOPs。注意力QK/AV按实际Q/K/V与序列长度另给理论估算，显式mask/window、softmax、RoPE、归一化及硬件tile填充的覆盖边界见[原始分析](sources/suite/profiler/)。',
              '记忆文本主体按全部实际尝试的输入/输出长度估算主要投影、MLP和因果注意力；末位置输出头按实际输出步数计，双卡分片不重复计。失败未完成工作保持未知或下界。见[text_major_ops.json](sources/suite/profiler/text_major_ops.json)。',
              '人脸五个ONNX模型按正式实际feed形状及调用次数统计Conv/Gemm/MatMul理论量，未覆盖算子和未知shape逐项保留；不是ORT硬件计数。检索仅对实际候选/查询的点积作理论计数，归一化、排序、图逻辑不在该数中。',
              'CTranslate2 Whisper原生编码/beam解码、Silero VAD及FBank等部分前后处理、控制API远端计算及CPU聚类未获得完整FLOPs，保持null/unavailable。不能将已覆盖部分汇总称为完整系统实测FLOPs。独立分析失败与未覆盖项目以原始terminal/profile_error记录为准。']
    write('03_计算量分析与覆盖范围.md','\n'.join(flops))
    graphs=['# 记忆文件与图结构','', '|视频|节点总数|voice/img/episodic/semantic|方向边条目|去重无向关系|正权孤立率|最终文件MiB|','|---|---:|---|---:|---:|---:|---:|']
    for v,s in data.items():
        g=s['graph'];x=read(ROOT/'output/experiment_results'/('m3-rebench-20261206-'+v)/'run-001/graph_extended.json')
        graphs.append(f'|{LABEL[v]}|{g["nodes"]}|{g["node_types"]}|{x["directional_edge_entries"]}|{x["unique_undirected_relationships_all_weights"]}|{percent(x["isolated_node_ratio"])}|{num(g["bytes"]/2**20)}|')
    graphs += ['', '有效邻接边定义为正权且两端节点存在；孤立率和按类型细分见graph_extended.json。方向条目与无向关系不混用。自动character映射数不是人工确认的真实人数。',
               '文本向量为1024维、源自固定Qwen3-Embedding revision；实际容器/显式dtype/向量数量另列。模型FP32输出、Python/NumPy存储表示和pickle文件大小不是同一概念，不能用每向量4096字节预算冒充最终图体积。',
               '每个片段的事件/语义列表、input_signature及最终索引可核对；空列表如实保留，不补写记忆。所有最终图已保存并重新加载，来源签名与进度核验结果见各视频graph_inspection.json。',
               '', '服务器大产物未下载。本轮视频、音频、face/voice缓存、最终图和checkpoint的绝对路径、大小及SHA见[大型产物清单](sources/suite/large_server_artifacts.json)。']
    for v,s in data.items():graphs += ['',f'## {LABEL[v]}', '',f'最终图：`{s["graph"]["path"]}`，SHA256 `{s["graph"]["sha256"]}`。',f'[结构核验]({source(v,"graph_inspection.json")}) · [扩展结构]({source(v,"graph_extended.json")})']
    write('04_记忆文件与图结构.md','\n'.join(graphs))
    qa=['# 检索流程与逐题结果','', '固定控制Prompt → Search/Answer → 查询Embedding → 实体候选约束、节点余弦、片段聚合 → 去重回填 → 最多5轮。逐轮查询、候选排名/分数、节点/片段ID与回填文本保存在原始事件及每题trace。',
        'LVBench原题time_reference采用正时间重叠映射至30秒片段，K=1/2/5，单轮候选排名与多轮累计并集分开；候选排名指标不等于实际回填覆盖。无相关项标注的视频Hit/Recall/MRR为null，不能用答案对错反推。',
        '', '|视频/题号|预测|标准|正确|秒|Search/Answer|唯一检索片段|','|---|---|---|---|---:|---|---:|']
    for v,q in quality.items():
        for row in q['results']:
            t=row['tools'];expected=row['reference'].get('answer','待人工评审')
            qa.append(f'|{LABEL[v]}/{row["id"]}|{row.get("predicted") or ("简答" if row["type"]=="short" else "非法/未答")}|{expected}|{row["correct"]}|{num(row["seconds"])}|{t["Search"]}/{t["Answer"]}|{len(t["retrieved_unique_clips"])}|')
    qa += ['', '评分从原始最终回答按原入口规则离线重算，未修改模型输出；简答只保留回答、参考点和待人工评审状态。', '', '## 肖申克简答原始回答', '']
    for row in quality['shawshank']['results']:
        if row['type']=='short':qa += ['### '+row['id'],'','````text',row.get('answer') or '未回答；原因：'+str(row.get('error_type')),'````','',f'人工评分：待评审。[完整记录]({source("shawshank","qa/"+row["id"]+".json")})','']
    qa += ['## 无记忆对照', '', '|题号|预测|标准|正确|秒|','|---|---|---|---|---:|']
    for row in nominal['shawshank']['results']:qa.append(f'|{row["id"]}|{row["predicted"]}|{row["reference"]["answer"]}|{row["correct"]}|{num(row["seconds"])}|')
    write('05_检索流程与逐题结果.md','\n'.join(qa))
    history=['# 历史对照、异常与缺测','', '历史值来自上一轮原始整理，不作为本轮新增实测。旧任务有修复、重启、恢复、旧clip32记忆复用及计时缺口；本轮每视频n=1、固定seed与统一恢复策略。不能据此直接作速度优化倍率或完整运行方差结论。',
             '', '|视频|旧建图主执行累计|新建图主执行累计|旧选择题|新选择题|','|---|---|---|---|---|']
    old={'796':('02:46:00','2/3'),'830':('≥02:13:03（有缺测）','3/3'),'lvbench':('03:08:35','12/19'),'shawshank':('06:45:11','10/10')}
    for v,s in data.items():history.append(f'|{LABEL[v]}|{old[v][0]}|{hms(s["ingest_execution_seconds"])}|{old[v][1]}|{quality[v]["mcq_correct"]}/{quality[v]["mcq_planned"]}|')
    history += ['', '历史电影无记忆对照也为10/10，因此电影常识题高分本身不是记忆效用证明。旧LVBench另有64.49秒独立验证未在其主运行累计内；旧830完整成本未知，不能补齐后算加速比。',
                '预检期间曾发生选卡初始化顺序导致的加载OOM，已修正为进程启动即固定UUID；另两次计时对照在预留交接瞬态被空闲检查拒绝，未执行模型推理。错误原始记录保留，均未混入正式成本。',
                '独立分析首轮因音频重构未启用同一FFmpeg配置而未通过SHA校验，随后ASR独立入口缺少原worker的NLTK_DATA配置；均在独立目录修正，并仅重跑对应分析步骤。最终正式音频SHA匹配且独立步骤成功；原始失败记录和分析成本保留，不混入正式运行。',
                '本次用户暂停发生在正式启动前。恢复后重新核验资源，使用2/3；用户随后授权0/1空闲时加入第二组。每个视频的实际GPU与并发窗口保留，不把不同占用环境当作严格无干扰重复。',
                '条件性缺测包括API账单费用、API流式TTFT、无独立标注的WER/DER/人脸与语义准确率、无单卡基线的加速比/并行效率、完整运行间方差，以及不受支持后端的完整FLOPs。正式图最终落盘的独立时间边界、完整构建过程的逐片段节点增长曲线若未单列，只报告已测外层/检查点/最终结构与重载，不离线编造保存时间或增长曲线。',
                '必测数据完整性、失败/重试、采样缺口与未闭合span逐视频见summary及metrics_coverage；不能用一个“全部指标完成”覆盖缺测。']
    write('06_历史对照_异常与缺测.md','\n'.join(history))
    for v,s in data.items():
        write('experiments/'+v+'.md','\n'.join(['# '+LABEL[v],'',f'状态：{s["status"]}；唯一片段 {s["counts"]["successful_unique"]}/{s["counts"]["planned"]}；n=1。',
             f'GPU组：{s["gpu_group"]}，UUID `{s["gpu_uuids"]}`。',f'建图全流程执行累计 {hms(s["ingest_execution_seconds"])}，RTF {num(s["ingest_rtf"],5)}；模型/线程嵌套时间不重复加总。',
             f'选择题 {quality[v]["mcq_correct"]}/{quality[v]["mcq_planned"]}，有效主回答 {quality[v]["valid"]}/{quality[v]["planned"]}。',
             f'[可重建汇总](../{source(v,"summary.json")}) · [配置](../{source(v,"config.json")}) · [逐尝试](../{source(v,"generation_attempts.json")}) · [检索质量](../{source(v,"retrieval_quality.json")})',
             '',f'![资源曲线](../plots/resources_{v}.png)'] ))
    save(BASE/'reports/report_totals.json',{'generated_at_utc':now(),'successful_clips':total_clips,'planned_clips':planned,'main_qa_planned':main_answers,'main_qa_valid':valid_answers,
           'no_memory_qa_planned':nominal['shawshank']['planned'],'main_mcq_correct':correct,'main_mcq_planned':mcq_n,'weighted_mcq_accuracy':correct/mcq_n,'equal_video_mcq_accuracy':equal,
           'formal_stage_execution_s':actual,'formal_ingest_execution_s':ingest,'formal_calendar_window_s':window,'full_runs_per_video':1,
           'metrics_all_complete_claimed':False,'independent_flops_status':read(BASE/'profiler/terminal.json',{}).get('status')})
    print(json.dumps({'reports_generated':7,'clip_count':total_clips,'main_answers':main_answers}))


if __name__=='__main__':main()
