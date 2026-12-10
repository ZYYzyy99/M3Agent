from rebench_telemetry import measured as _rb_measured, measured_call as _rb_call, measured_subprocess as _rb_subprocess
"""Atomic per-clip graph checkpoints and input-bound memory caches."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
from .config import ROOT, ConfigurationError, load_config
from .embeddings import embedding_signature

@_rb_measured('json_cache_write')
def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as f:
        json.dump(value, f, ensure_ascii=True, indent=2)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)

def build_signature(sample):
    cfg = load_config()
    manifest = json.loads((Path(sample['mem_path']).parent / 'input_manifest.json').read_text())
    payload = {'input': manifest, 'memory': cfg['memory'], 'embedding': embedding_signature(), 'asr': cfg['asr'], 'matching': json.loads((ROOT / 'configs/memory_config.json').read_text()), 'processing': json.loads((ROOT / 'configs/processing_config.json').read_text()), 'prompt_sha256': hashlib.sha256((ROOT / 'mmagent/prompts.py').read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

def checkpoint_path(sample):
    return Path(sample['mem_path']).with_name('memory.checkpoint.pkl')

@_rb_measured('checkpoint_restore')
def restore_checkpoint(sample, fresh_graph, signature):
    path = checkpoint_path(sample)
    if not path.exists():
        return (fresh_graph, -1)
    if not sample.get('resume', False):
        raise ConfigurationError('Graph checkpoint exists; use --resume with the same configuration')
    with path.open('rb') as f:
        bundle = pickle.load(f)
    if bundle['signature'] != signature:
        raise ConfigurationError('Checkpoint input, model, prompt or processing configuration differs')
    return (bundle['graph'], bundle['last_completed_clip'])

@_rb_measured('checkpoint_save')
def save_checkpoint(sample, graph, clip_id, total, signature, *, started):
    path = checkpoint_path(sample)
    temporary = path.with_name(path.name + '.partial')
    bundle = {'schema_version': 1, 'graph': graph, 'last_completed_clip': clip_id, 'signature': signature, 'saved_at_unix': time.time()}
    with temporary.open('wb') as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    if path.exists():
        previous = path.with_name('memory.checkpoint.previous.pkl')
        link = previous.with_name(previous.name + '.partial')
        if link.exists():
            link.unlink()
        os.link(path, link)
        link.replace(previous)
    temporary.replace(path)
    atomic_json(path.parent / 'build_progress.json', {'stage': 'memorize', 'status': 'running', 'completed_clips': clip_id + 1, 'total_clips': total, 'last_completed_clip': clip_id, 'nodes': len(graph.nodes), 'edges': len(graph.edges), 'updated_at_unix': time.time(), 'session_elapsed_seconds': time.monotonic() - started, 'signature': signature})

def memory_input_signature(video_context, clip_path):
    from mmagent.prompts import prompt_generate_memory_with_ids_sft
    cfg = load_config()
    h = hashlib.sha256()
    with Path(clip_path).open('rb') as f:
        for block in iter(lambda : f.read(1024 * 1024), b''):
            h.update(block)
    h.update(json.dumps(video_context, sort_keys=True).encode())
    h.update(json.dumps(cfg['memory'], sort_keys=True).encode())
    h.update(prompt_generate_memory_with_ids_sft.encode())
    return h.hexdigest()

@_rb_measured('memory_cache_read')
def load_memory_cache(path, signature):
    path = Path(path)
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if value.get('input_signature') != signature:
        raise ConfigurationError('Cached memory input or entity IDs differ; refusing unsafe replay')
    for field in ('episodic', 'semantic'):
        if not isinstance(value.get(field), list) or not all((isinstance(s, str) for s in value[field])):
            raise ValueError('Invalid cached memories')
    return (value['episodic'], value['semantic'])
