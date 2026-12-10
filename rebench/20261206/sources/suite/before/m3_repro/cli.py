import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from .config import ROOT, ConfigurationError, load_config, validate_stage
from .metrics import timed


def configure_process():
    cfg = load_config()
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    compatibility = ROOT/'output/driver-compat/595.99.02/extracted/usr/lib/x86_64-linux-gnu'
    driver_version = Path('/proc/driver/nvidia/version')
    if compatibility.is_dir() and driver_version.exists() and '595.99.02' in driver_version.read_text():
        existing = os.environ.get('LD_LIBRARY_PATH', '').split(os.pathsep)
        os.environ['LD_LIBRARY_PATH'] = os.pathsep.join([str(compatibility)]+[p for p in existing if p and p!=str(compatibility)])
    os.chdir(ROOT)
    ffbin = cfg['paths']['ffmpeg_bin']
    os.environ['PATH'] = ffbin + os.pathsep + os.environ.get('PATH', '')
    os.environ['IMAGEIO_FFMPEG_EXE'] = str(Path(ffbin)/'ffmpeg')
    os.environ['FFMPEG_BINARY'] = str(Path(ffbin)/'ffmpeg')
    os.environ.setdefault('HF_HOME', '/NVME2/liangh/cache/m3-agent/huggingface')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    return cfg


def validate_gpu_list(selected):
    if not selected or len(selected) != len(set(selected)):
        raise ConfigurationError('Set M3_GPU_UUIDS to unique, currently idle GPU UUIDs')
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,memory.used,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    available = {p[0].strip(): (int(p[1]), int(p[2]))
                 for line in raw.splitlines() if (p := line.split(','))}
    for uuid in selected:
        if uuid not in available:
            raise ConfigurationError('GPU UUID not found: '+uuid)
        used, utilization = available[uuid]
        if used > 512 or utilization > 5:
            from .reservation import owned_anchor_is_only_compute_user
            if not owned_anchor_is_only_compute_user(uuid, used, utilization):
                raise ConfigurationError('Selected GPU is busy: '+uuid)
    return selected


def select_gpus():
    selected = [x.strip() for x in os.environ.get('M3_GPU_UUIDS', '').split(',') if x.strip()]
    validate_gpu_list(selected)
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(selected)
    os.environ['M3_GPU_SELECTION_VALIDATED'] = '1'


def wait_for_idle_gpus(timeout=30):
    """Allow the previous project's process to finish CUDA teardown; never relax the idle limits."""
    deadline = time.monotonic() + timeout
    selected = [s.strip() for s in os.environ.get('M3_GPU_UUIDS', '').split(',') if s.strip()]
    while True:
        try:
            validate_gpu_list(selected)
            return
        except ConfigurationError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(1)


def doctor():
    cfg = load_config()
    packages = {}
    for name in ['torch','torchvision','torchaudio','transformers','qwen-omni-utils',
                 'openai','insightface','onnxruntime','moviepy','hdbscan','flash-attn']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    stages = {}
    for stage in ['prepare','preprocess','memorize','ask']:
        try:
            validate_stage(stage)
            stages[stage] = {'configured': True, 'authenticated_tested': False}
        except ConfigurationError as exc:
            stages[stage] = {'configured': False, 'reason': str(exc)}
    model = Path(cfg['memory']['checkpoint'])
    required = [model/'config.json', model/'model.safetensors.index.json',
                Path(cfg['paths']['speaker_checkpoint'])]
    try:
        index = json.loads((model/'model.safetensors.index.json').read_text())
        required += [model/name for name in sorted(set(index['weight_map'].values()))]
    except FileNotFoundError:
        pass
    face_files = sorted((Path(cfg['paths']['insightface_root'])/'models/buffalo_l').glob('*.onnx'))
    report = {'project': str(ROOT), 'python': sys.executable, 'packages': packages,
              'model_files': {str(p): p.is_file() for p in required},
              'face_onnx_count': len(face_files), 'speakerlab_present': (ROOT/'speakerlab').exists(),
              'model_manifest_verified': (ROOT/'output/runtime/model_manifest.json').exists(),
              'ffmpeg_present': (Path(cfg['paths']['ffmpeg_bin'])/'ffmpeg').is_file(),
              'api_stages': stages, 'video_preprocessing_executed': False,
              'note': 'This command does not call APIs, load model weights or initialize CUDA.'}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def prepare(args):
    # Check local assets and credentials before media I/O.
    validate_stage('prepare')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', args.run_id):
        raise ValueError('Invalid run ID')
    full_video = getattr(args, 'full_video', False)
    requested = args.duration if args.duration is not None else 180
    if full_video and args.duration is not None:
        raise ValueError('Choose --full-video or --duration, not both')
    if (not full_video and not 0 < requested <= 600) or not math.isfinite(args.start) or args.start < 0:
        raise ValueError('Initial smoke run requires 0 < duration <= 600 seconds and start >= 0')
    cfg = load_config()
    video = Path(args.video).resolve(strict=True)
    ffbin = Path(cfg['paths']['ffmpeg_bin'])
    probe = json.loads(subprocess.check_output([str(ffbin/'ffprobe'), '-v','error',
        '-show_entries','format=duration','-of','json',str(video)], text=True))
    available = float(probe['format']['duration'])-args.start
    if available <= 0:
        raise ValueError('Start time exceeds source duration')
    duration = available if full_video else min(requested, available)
    folder = ROOT/'output/runs'/args.run_id
    resume = getattr(args, 'resume', False)
    if folder.exists() and not resume:
        raise FileExistsError('Run already exists; choose a new run ID: '+str(folder))
    from .checkpoints import atomic_json
    source_stat = video.stat()
    manifest = {'source':str(video), 'source_bytes':source_stat.st_size,
        'source_mtime_ns':source_stat.st_mtime_ns, 'source_start_seconds':args.start,
        'duration_seconds':duration, 'clips':math.ceil(duration/30), 'full_video':full_video,
        'face_sampling_fps':json.loads((ROOT/'configs/processing_config.json').read_text())['fps'],
        'memorization_video_sampling':'qwen_omni_utils defaults, unmodified',
        'audio_export':'16kHz mono PCM WAV','source_modified':False,
        'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
    if (folder/'input_manifest.json').exists():
        if json.loads((folder/'input_manifest.json').read_text()) != manifest:
            raise ConfigurationError('Prepare resume input/settings differ from existing manifest')
    clips = folder/'clips'
    clips.mkdir(parents=True, exist_ok=True)
    audio_dir = folder/'asr_audio'
    audio_dir.mkdir(exist_ok=True)
    intermediate = folder/'intermediate_outputs'
    intermediate.mkdir(exist_ok=True)
    sample = {'id':args.run_id,'video_path':str(video),'clip_path':str(clips),
              'intermediate_outputs':str(intermediate),'mem_path':str(folder/'memory.pkl')}
    data_file = folder/'data.jsonl'
    if not data_file.exists():
        data_file.write_text(json.dumps(sample)+'\n')
    atomic_json(folder/'input_manifest.json', manifest)
    audio_map = {}
    with timed('video_prepare', duration_seconds=duration):
        for i in range(math.ceil(duration/30)):
            length = min(30, duration-i*30)
            clip = clips/f'{i}.mp4'
            if not clip.exists():
                temporary_clip=clips/f'{i}.partial.mp4'
                subprocess.run([str(ffbin/'ffmpeg'),'-nostdin','-v','error','-y','-ss',str(args.start+i*30),
                    '-i',str(video),'-t',str(length),'-map','0:v:0','-map','0:a:0?',
                    '-c:v','libx264','-preset','veryfast','-crf','18','-threads','2',
                    '-c:a','aac','-ac','2',str(temporary_clip)],check=True)
                temporary_clip.replace(clip)
            wav = audio_dir/f'clip_{i}.wav'
            if not wav.exists():
                temporary_wav=audio_dir/f'clip_{i}.partial.wav'
                subprocess.run([str(ffbin/'ffmpeg'),'-nostdin','-v','error','-y','-i',str(clip),
                    '-vn','-ac','1','-ar','16000','-c:a','pcm_s16le',str(temporary_wav)],check=True)
                temporary_wav.replace(wav)
            audio_map[f'clip_{i}'] = ''
            atomic_json(folder/'prepare_progress.json', {'stage':'prepare','status':'running',
                'completed_clips':i+1,'total_clips':manifest['clips'],'updated_at_unix':time.time()})
    (folder/'asr-url-map.example.json').write_text(json.dumps(audio_map,indent=2))
    atomic_json(folder/'prepare_progress.json', {'stage':'prepare','status':'complete',
        'completed_clips':manifest['clips'],'total_clips':manifest['clips'],'updated_at_unix':time.time()})
    print(json.dumps({'data_file':str(data_file),'memory_path':sample['mem_path']}))
    return data_file, sample


def worker(stage, data_file, resume=False):
    validate_stage(stage)
    if stage == 'memorize':
        wait_for_idle_gpus()
    select_gpus()
    if stage == 'memorize' and len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) < 2:
        raise ConfigurationError('The configured BF16 memory split requires two idle GPUs')
    entries = [json.loads(line) for line in Path(data_file).read_text().splitlines() if line.strip()]
    for sample in entries:
        sample['resume'] = resume
        if not sample.get('intermediate_outputs') and sample.get('intermediate_path'):
            sample['intermediate_outputs'] = sample['intermediate_path']
        cfg = load_config()
        if cfg['asr']['provider'] == 'fun_asr' and not os.environ.get('M3_ASR_URL_MAP'):
            raise ConfigurationError('Set M3_ASR_URL_MAP to the audio URL map before running Fun-ASR')
        if stage == 'preprocess':
            from m3_agent.memorization_intermediate_outputs import streaming_process_video
            with timed('preprocess_total', sample_id=sample.get('id')):
                streaming_process_video(sample)
            from .asr import close_local_asr
            close_local_asr()
        else:
            from .asr import local_asr_signature
            expected_asr = local_asr_signature()
            folder = Path(sample['intermediate_outputs'])
            for clip in Path(sample['clip_path']).iterdir():
                if not clip.stem.isdecimal() or clip.suffix.lower() not in ('.mp4', '.mov', '.webm'):
                    continue
                voice = folder / ('clip_' + clip.stem + '_voices.json')
                asr = folder / ('clip_' + clip.stem + '_voices_asr.json')
                face = folder / ('clip_' + clip.stem + '_faces.json')
                if not all(p.is_file() for p in (voice, asr, face)):
                    raise ConfigurationError('Run preprocess first; cached ASR/voice/face results are required before Memorization')
                if json.loads(asr.read_text())['signature'] != expected_asr:
                    raise ConfigurationError('ASR cache model settings differ; use a new run ID')
            from mmagent.videograph import VideoGraph
            from m3_agent.memorization_memory_graphs import streaming_process_video
            if Path(sample['mem_path']).exists():
                if resume:
                    from .checkpoints import build_signature
                    state=json.loads((Path(sample['mem_path']).parent/'build_progress.json').read_text())
                    if state.get('status')=='complete' and state.get('signature')==build_signature(sample):
                        continue
                raise FileExistsError('Graph exists; use a new run ID to preserve experimental provenance')
            memory_cfg = json.loads((ROOT/'configs/memory_config.json').read_text())
            graph = VideoGraph(**memory_cfg)
            from .embeddings import ensure_graph_embedding
            ensure_graph_embedding(graph, initialize=True)
            with timed('memorization_total', sample_id=sample.get('id')):
                graph = streaming_process_video(graph, sample)
            provenance = Path(sample['mem_path']).with_suffix('.embedding.json')
            provenance.write_text(json.dumps(graph.text_embedding_signature, indent=2))


def ask(args):
    validate_stage('ask')
    from .control import answer_question
    memory = Path(args.mem_path).resolve(strict=True)
    result = answer_question(memory, args.question, args.before_clip)
    target = memory.parent/'answers.jsonl'
    with target.open('a') as f:
        f.write(json.dumps(result,ensure_ascii=True)+'\n')
    print(json.dumps({'status':result['status'],'answer':result['answer'],'trace_file':str(target)},ensure_ascii=False))
    return 0 if result['status']=='answered' else 1


def main():
    configure_process()
    parser = argparse.ArgumentParser(description='M3-Agent reproduction copy: no implicit video or API jobs')
    commands = parser.add_subparsers(dest='command',required=True)
    commands.add_parser('doctor',help='Offline dependency/model/config inspection; no media processing')
    for name in ('prepare','run'):
        p = commands.add_parser(name)
        p.add_argument('--video',required=True)
        p.add_argument('--run-id',required=True)
        p.add_argument('--start',type=float,default=0)
        p.add_argument('--duration',type=float,default=None,help='Seconds; default 180 for smoke tests')
        p.add_argument('--full-video',action='store_true',help='Process all remaining source video')
        p.add_argument('--resume',action='store_true')
        if name=='run':p.add_argument('--question',required=True)
    for name in ('preprocess','memorize'):
        p=commands.add_parser(name)
        p.add_argument('--data-file',required=True)
        p.add_argument('--resume',action='store_true')
    p=commands.add_parser('ask')
    p.add_argument('--mem-path',required=True)
    p.add_argument('--question',required=True)
    p.add_argument('--before-clip',type=int)
    args=parser.parse_args()
    if args.command=='doctor':doctor();return 0
    if args.command=='prepare':prepare(args);return 0
    if args.command in ('preprocess','memorize'):worker(args.command,args.data_file,resume=args.resume);return 0
    if args.command=='ask':return ask(args)
    validate_stage('all')
    select_gpus()
    data_file,sample=prepare(args)
    for stage in ('preprocess','memorize'):
        command=[sys.executable,'-m','m3_repro.cli',stage,'--data-file',str(data_file)]
        if args.resume:command.append('--resume')
        subprocess.run(command,check=True)
    args.mem_path=sample['mem_path']
    args.before_clip=None
    return ask(args)


if __name__=='__main__':
    try:
        sys.exit(main())
    except ConfigurationError as exc:
        print('Configuration required: '+str(exc),file=sys.stderr)
        sys.exit(2)
