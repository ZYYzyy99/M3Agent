import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationError(RuntimeError):
    pass


def load_config():
    from dotenv import load_dotenv
    load_dotenv(ROOT / 'configs/.env', override=False)
    path = Path(os.environ.get('M3_REPRO_CONFIG', ROOT / 'configs/repro.json'))
    with path.open() as f:
        cfg = json.load(f)
    profile = os.environ.get('M3_EMBEDDING_PROFILE')
    if profile:
        if profile not in cfg.get('embedding_profiles', {}):
            raise ConfigurationError('Unknown embedding profile: ' + profile)
        cfg['embedding'].update(cfg['embedding_profiles'][profile])
    if os.environ.get('M3_EMBEDDING_DEVICE'):
        cfg['embedding']['device'] = os.environ['M3_EMBEDDING_DEVICE']
    if os.environ.get('M3_EMBEDDING_GPU_UUID'):
        cfg['embedding']['gpu_uuid'] = os.environ['M3_EMBEDDING_GPU_UUID']
    return cfg


def setting(section, key, default=None):
    env_name = section.get(key + '_env')
    value = os.environ.get(env_name) if env_name else None
    return value or section.get(key) or default


def secret(section):
    name = section.get('api_key_env', '')
    value = os.environ.get(name, '').strip()
    if not value or value.lower().startswith(('your_', 'replace_', '<')):
        raise ConfigurationError('Missing credential: set ' + (name or 'api_key_env in configs/repro.json'))
    return value


def validate_local_asr(section):
    required = [Path(section['python']), Path(section['checkpoint'])/'model.bin',
                Path(section['alignment_checkpoint'])/'config.json',
                Path(section['alignment_checkpoint'])/'model.safetensors',
                Path(section['diarization_checkpoint'])/'config.yaml',
                Path('/home/liangh/.cache/m3-agent/nltk_data/tokenizers/punkt_tab/english/collocations.tab')]
    required += [Path(section[k])/'m3-model-manifest.json'
                 for k in ('checkpoint', 'alignment_checkpoint', 'diarization_checkpoint')]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise ConfigurationError('Local ASR assets incomplete; download models and authorize pyannote with HF_TOKEN. Missing: ' + ', '.join(missing))


def validate_stage(stage):
    cfg = load_config()
    stages = {'prepare': ['asr', 'embedding'],
              'preprocess': ['asr'], 'memorize': ['asr', 'embedding'],
              'ask': ['embedding', 'control'], 'all': ['asr', 'embedding', 'control']}
    for name in stages[stage]:
        section = cfg[name]
        if name == 'embedding' and section.get('provider') == 'local_qwen3':
            from .embeddings import embedding_signature
            embedding_signature(section)
            if not Path(section['python']).is_file():
                raise ConfigurationError('Missing qwen3-embedding environment')
            continue
        if name == 'asr':
            provider = section.get('provider')
            if provider == 'whisperx':
                validate_local_asr(section['whisperx'])
                continue
            if provider not in ('deepgram', 'fun_asr'):
                raise ConfigurationError('Choose asr.provider=deepgram or fun_asr in configs/repro.json')
            section = section[provider]
        secret(section)
        if not setting(section, 'base_url'):
            raise ConfigurationError('Missing ' + name + ' base_url')
        if section.get('provider') == 'azure' and not setting(section, 'api_version'):
            raise ConfigurationError('Azure requires api_version')
    return cfg
