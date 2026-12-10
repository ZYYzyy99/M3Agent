from rebench_telemetry import logical_embedding
"""One text embedding space, with explicit query/document input roles."""
import hashlib
import json
import math
from pathlib import Path
import threading
import time

from .config import ConfigurationError, load_config
from .local_rpc import LocalWorker
from .metrics import record

_worker = None
_worker_signature = None
_lock = threading.Lock()


def embedding_signature(section=None):
    section = section or load_config()['embedding']
    if section.get('provider') != 'local_qwen3':
        raise ConfigurationError('Select embedding.provider=local_qwen3')
    folder = Path(section['checkpoint'])
    manifest_path = folder / 'm3-model-manifest.json'
    if not manifest_path.is_file():
        raise ConfigurationError('Embedding model has no verified download manifest: ' + str(folder))
    manifest = json.loads(manifest_path.read_text())
    if manifest['repo'] != section['model']:
        raise ConfigurationError('Embedding checkpoint does not match configured model')
    revision = section.get('revision')
    if revision and revision != manifest['revision']:
        raise ConfigurationError('Embedding checkpoint revision mismatch')
    return {'schema_version': 1, 'model': section['model'], 'revision': manifest['revision'],
            'dimension': int(section['dimension']), 'pooling': 'last_non_padding_token',
            'normalization': 'l2', 'max_length': int(section.get('max_length', 8192)),
            'query_instruction': section['query_instruction']}


def ensure_graph_embedding(graph, *, initialize=False):
    expected = embedding_signature()
    stored = getattr(graph, 'text_embedding_signature', None)
    text_nodes = [n for n in graph.nodes.values() if n.type in ('episodic', 'semantic')]
    if stored is None:
        if not initialize or text_nodes:
            raise ConfigurationError('Graph has no text embedding provenance; rebuild using this configuration')
        graph.text_embedding_signature = expected
    elif stored != expected:
        raise ConfigurationError('Graph text embedding model, revision or encoding settings differ; use a separate graph')
    for node in text_nodes:
        if any(len(vector) != expected['dimension'] for vector in node.embeddings):
            raise ConfigurationError('Stored graph text vector dimension is inconsistent')
    return expected


@logical_embedding
def encode(texts, *, role):
    global _worker, _worker_signature
    if role not in ('query', 'document'):
        raise ValueError('Explicit embedding role must be query or document')
    if not texts:
        return [], 0
    if not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError('Embedding inputs must be non-empty strings')
    section = load_config()['embedding']
    signature = embedding_signature(section)
    with _lock:
        if _worker is None or _worker_signature != signature:
            if _worker is not None:
                _worker.close()
            visible = ''
            if section.get('device', 'cpu') != 'cpu':
                from .cli import validate_gpu_list
                visible = section.get('gpu_uuid', '')
                validate_gpu_list([visible])
            _worker = LocalWorker(section['python'], 'm3_repro.embedding_worker',
                cuda_visible=visible, timeout=section.get('timeout_seconds', 600))
            _worker_signature = signature
        begin = time.perf_counter()
        result = _worker.request({'texts': list(texts), 'role': role, 'signature': signature})
    vectors = result['vectors']
    if len(vectors) != len(texts):
        raise RuntimeError('Embedding count mismatch')
    for vector in vectors:
        norm = sum(x * x for x in vector) ** 0.5
        if len(vector) != signature['dimension'] or not all(math.isfinite(x) for x in vector) or abs(norm - 1) > 1e-3:
            raise RuntimeError('Embedding dimension, finite-value or normalization validation failed')
    record('embedding', ok=True, provider='local_qwen3', model=signature['model'],
           role=role, count=len(texts), seconds=time.perf_counter()-begin,
           local_input_tokens=result['input_tokens'], billable_api_tokens=0,
           dimension=signature['dimension'], device=section.get('device', 'cpu'))
    # Compatibility token count: local tokenizer work, never API-billed tokens.
    return vectors, result['input_tokens']


def encode_documents(texts):
    return encode(texts, role='document')


def encode_queries(texts):
    return encode(texts, role='query')
