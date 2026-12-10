import os
from rebench_telemetry import context as _rb_context, CONTEXT as _rb_context_var
import json
import re

from .clients import chat
from .config import load_config
from .metrics import timed, record

SYSTEM = "You are given a question and some relevant knowledge. Your task is to reason about whether the provided knowledge is sufficient to answer the question. If it is sufficient, output [Answer] followed by the answer. If it is not sufficient, output [Search] and generate a query that will be encoded into embeddings for a vector similarity search. The query will help retrieve additional information from a memory bank.\n\nQuestion: {question}"
INSTRUCTION = """

Output the answer in the format:
Action: [Answer] or [Search]
Content: {content}

If the answer cannot be derived yet, the {content} should be a single search query that would help retrieve the missing information. The search {content} needs to be different from the previous.
You can get the mapping relationship between character ID and name by using search query such as: "What is the name of <character_{i}>" or "What is the character id of {name}".
After obtaining the mapping, it is best to use character ID instead of name for searching.
If the answer can be derived from the provided knowledge, the {content} is the specific answer to the question. Only name can appear in the answer, not character ID like <character_{i}>."""


class ActionFormatError(ValueError):
    pass


def parse_action(response):
    text = response.split('</think>')[-1].strip()
    text = re.sub(r'^```(?:text|plaintext)?\s*\n', '', text)
    text = re.sub(r'\n```\s*$', '', text)
    match = re.fullmatch(r'\s*Action:\s*\[(Search|Answer)\]\s*Content:\s*(.+?)\s*',
                         text, re.DOTALL | re.IGNORECASE)
    if not match:
        raise ActionFormatError('Expected Action: [Search|Answer] and non-empty Content')
    content = match.group(2).strip()
    if re.search(r'^\s*Action:', content, re.MULTILINE):
        raise ActionFormatError('Multiple actions in one response')
    return match.group(1).title(), content


def run_control(question, search_fn, rounds=5, complete=chat):
    conversations = [{'role': 'system', 'content': SYSTEM.format(question=question)},
                     {'role': 'user', 'content': 'Searched knowledge: {}'}]
    clips, trace = [], []
    for index in range(rounds):
        conversations[-1]['content'] += INSTRUCTION
        if index == rounds-1:
            conversations[-1]['content'] += '\n(The Action of this round must be [Answer]. If there is insufficient information, you can make reasonable guesses.)'
        call_id='control:'+os.environ.get('M3_REBENCH_EXPERIMENT','test')+':'+str(_rb_context_var.get().get('condition','memory'))+':'+str(_rb_context_var.get().get('unit_id'))+':'+str(index+1)
        with _rb_context(round=index+1,control_call_id=call_id):
            response, _ = complete(conversations)
        conversations.append({'role': 'assistant', 'content': response})
        action, content = parse_action(response)
        item = {'round': index+1, 'action': action, 'content': content}
        trace.append(item)
        record('control_action', round=index+1, action=action)
        if action == 'Answer':
            return {'status': 'answered', 'question': question, 'answer': content,
                    'trace': trace, 'conversations': conversations}
        if index == rounds-1:
            return {'status': 'no_final_answer', 'question': question, 'answer': None,
                    'trace': trace, 'conversations': conversations}
        with timed('retrieval', round=index+1):
            memories, clips = search_fn(content, clips)
        item['retrieved_memories'] = memories
        message = 'Searched knowledge: '+json.dumps(memories, ensure_ascii=False)
        if not memories:
            message += '\n(The search result is empty. Please try searching from another perspective.)'
        conversations.append({'role': 'user', 'content': message})
    raise ValueError('Control rounds must be positive')


def answer_question(mem_path, question, before_clip=None):
    # These imports must remain CPU-only and must not initialize face/voice models.
    import sys
    import mmagent.videograph as graph_module
    sys.modules.setdefault('videograph', graph_module)
    from mmagent.utils.general import load_video_graph
    from mmagent.retrieve import search
    graph = load_video_graph(str(mem_path))
    if graph is None:
        raise FileNotFoundError(mem_path)
    from .embeddings import ensure_graph_embedding
    ensure_graph_embedding(graph)
    if before_clip is not None:
        graph.truncate_memory_by_clip(before_clip, False)
    graph.refresh_equivalences()
    cfg = load_config()

    def retrieve(query, clips):
        if 'character id' in query:
            memories, _, _ = search(graph, query, [], mem_wise=True, topk=20, before_clip=before_clip)
            return memories, clips
        memories, clips, _ = search(graph, query, clips, threshold=0.5, topk=2, before_clip=before_clip)
        return memories, clips

    with timed('question_total'):
        return run_control(question, retrieve, rounds=int(cfg['control']['max_rounds']))
