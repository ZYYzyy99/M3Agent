import json
import re


def decode_memories(text):
    value = text.strip()
    value = re.sub(r'^```(?:json)?\s*\n', '', value)
    value = re.sub(r'\n```\s*$', '', value)
    obj = json.loads(value)
    if not isinstance(obj, dict):
        raise ValueError('Memory model must return a JSON object')
    episodic = obj.get('video_descriptions', obj.get('video_description'))
    semantic = obj.get('high_level_conclusions')
    for name, memories in [('episodic',episodic),('semantic',semantic)]:
        if not isinstance(memories,list) or not all(isinstance(x,str) and x.strip() for x in memories):
            raise ValueError('Expected '+name+' memory as list of non-empty strings')
    return episodic, semantic
