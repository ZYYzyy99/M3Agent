"""Loaded only by qwen3-embedding Python; never imported by Memorization."""
import os
import time
from rebench_telemetry import record

from .config import load_config
from .local_rpc import serve

model = tokenizer = None


def handle(request):
    global model, tokenizer
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    from .embeddings import embedding_signature
    section = load_config()['embedding']
    signature = embedding_signature(section)
    if request['signature'] != signature:
        raise ValueError('Parent and embedding worker configurations differ')
    if model is None:
        torch.set_num_threads(int(section.get('cpu_threads', 4)))
        dtype = torch.float32 if section.get('device', 'cpu') == 'cpu' else torch.bfloat16
        tokenizer = AutoTokenizer.from_pretrained(section['checkpoint'], local_files_only=True, padding_side='left')
        model = AutoModel.from_pretrained(section['checkpoint'], local_files_only=True,
            torch_dtype=dtype, attn_implementation='sdpa').to(section.get('device', 'cpu')).eval()
        if int(section['dimension']) > model.config.hidden_size:
            raise ValueError('Requested embedding dimension exceeds model hidden size')
    texts = request['texts']
    if request['role'] == 'query':
        texts = ['Instruct: ' + section['query_instruction'] + '\nQuery:' + text for text in texts]
    vectors, token_count = [], 0
    batch_size = int(section.get('batch_size', 4))
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
            max_length=int(section.get('max_length', 8192)), return_tensors='pt').to(model.device)
        batch_begin = time.perf_counter()
        effective = int(batch.attention_mask.sum())
        token_count += effective
        with torch.inference_mode():
            hidden = model(**batch, use_cache=False).last_hidden_state
            # Left padding guarantees the last position is the final valid token.
            pooled = hidden[:, -1, :int(section['dimension'])].float()
            pooled = F.normalize(pooled, p=2, dim=1)
        vectors.extend(pooled.cpu().tolist())
        record('embedding_batch', ok=True, seconds=time.perf_counter()-batch_begin, role=request['role'], text_count=int(batch.input_ids.shape[0]), effective_tokens=effective, padded_shape=list(batch.input_ids.shape), dtype=str(model.dtype), device=str(model.device))
    return {'vectors': vectors, 'input_tokens': token_count}


if __name__ == '__main__':
    serve(handle)
