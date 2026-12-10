from concurrent.futures import ThreadPoolExecutor
import time
import uuid
from rebench_telemetry import context

from .config import ConfigurationError, load_config, secret, setting
from .metrics import record


def client_for(section, timeout):
    from openai import AzureOpenAI, OpenAI
    kwargs = {'api_key': secret(section), 'timeout': timeout, 'max_retries': 0}
    base = setting(section, 'base_url')
    if not base:
        raise ConfigurationError('Configure base_url for API service')
    if section.get('provider') == 'azure':
        return AzureOpenAI(azure_endpoint=base, api_version=setting(section, 'api_version'), **kwargs)
    return OpenAI(base_url=base, **kwargs)


def request_with_retry(stage, section, operation):
    attempts = int(section.get('max_attempts', 3))
    from rebench_telemetry import CONTEXT
    previous = CONTEXT.get()
    call_id = previous.get('control_call_id') or uuid.uuid4().hex
    for attempt in range(1, attempts + 1):
        CONTEXT.set({**previous, 'call_id':call_id, 'request_id':uuid.uuid4().hex, 'attempt':attempt})
        started = time.perf_counter()
        try:
            response = operation()
        except Exception as exc:
            status = getattr(exc, 'status_code', None)
            record(stage, ok=False, attempt=attempt, seconds=time.perf_counter()-started,
                   error_type=type(exc).__name__, http_status=status)
            retry = status in (408, 429) or (status is not None and status >= 500)
            retry = retry or type(exc).__name__ in ('APITimeoutError', 'APIConnectionError')
            if not retry or attempt == attempts:
                CONTEXT.set(previous)
                raise
            time.sleep(min(2 ** attempt, 20))
        else:
            usage = getattr(response, 'usage', None)
            record(stage, ok=True, attempt=attempt, seconds=time.perf_counter()-started,
                   model=getattr(response, 'model', setting(section, 'model')),
                   request_id=getattr(response, 'id', None),
                   system_fingerprint=getattr(response, 'system_fingerprint', None),
                   usage=usage.model_dump() if usage else None)
            CONTEXT.set(previous)
            return response


def chat(messages, service='control', timeout=None):
    section = load_config()[service]
    timeout = timeout or section.get('timeout_seconds', 120)
    client = client_for(section, timeout)
    kwargs = {'model': setting(section, 'deployment', setting(section, 'model')), 'messages': messages,
              'max_tokens': section.get('max_tokens', 4096)}
    if service == 'control':
        kwargs['extra_body'] = {'thinking': {'type': 'enabled' if section.get('thinking', True) else 'disabled'}}
        if section.get('thinking', True):
            kwargs['reasoning_effort'] = section.get('reasoning_effort', 'low')
        else:
            kwargs['temperature'] = section.get('temperature', 0.6)
    else:
        kwargs['temperature'] = section.get('temperature', 0)
    try:
        response = request_with_retry(service, section, lambda: client.chat.completions.create(**kwargs))
    finally:
        client.close()
    choice = response.choices[0]
    if choice.finish_reason != 'stop':
        raise RuntimeError('Incomplete API action: finish_reason=' + str(choice.finish_reason))
    content = choice.message.content
    if not content or not content.strip():
        raise RuntimeError('API returned no final content')
    return content, response.usage.total_tokens if response.usage else 0


def legacy_chat(model, messages, timeout=120):
    cfg = load_config()
    if model == cfg['control']['model']:
        return chat(messages, 'control', timeout)
    if model == cfg['evaluation']['model']:
        return chat(messages, 'evaluation', timeout)
    raise ConfigurationError('No chat adapter configured for model ' + model)


def embedding(model, text, timeout=30, *, role=None):
    section = load_config()['embedding']
    if section.get('provider') == 'local_qwen3':
        from .embeddings import encode
        if model != section['model']:
            raise ConfigurationError('Embedding request model differs from configured local model')
        vectors, tokens = encode([text], role=role)
        return vectors[0], tokens
    if model != section['model']:
        raise ConfigurationError('Embedding model must match stored graph: ' + section['model'])
    client = client_for(section, timeout)
    try:
        response = request_with_retry('embedding', section, lambda: client.embeddings.create(
            input=text, model=setting(section, 'deployment', setting(section, 'model'))))
    finally:
        client.close()
    vector = response.data[0].embedding
    import math
    if not vector or not all(math.isfinite(x) for x in vector) or not any(vector):
        raise RuntimeError('Invalid embedding returned by service')
    return vector, response.usage.total_tokens


def parallel_embeddings(model, texts, timeout=30, *, role=None):
    section = load_config()['embedding']
    if section.get('provider') == 'local_qwen3':
        from .embeddings import encode
        if model != section['model']:
            raise ConfigurationError('Embedding request model differs from configured local model')
        return encode(texts, role=role)
    if not texts:
        return [], 0
    workers = min(len(texts), int(load_config()['embedding'].get('concurrency', 2)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        responses = list(pool.map(lambda text: embedding(model, text, timeout, role=role), texts))
    vectors = [item[0] for item in responses]
    if len({len(v) for v in vectors}) != 1:
        raise RuntimeError('Inconsistent embedding dimensions')
    return vectors, sum(item[1] for item in responses)
