from rebench_telemetry import measured as _rb_measured, measured_call as _rb_call, measured_subprocess as _rb_subprocess
import json
import re

@_rb_measured('memory_json_validation')
def decode_memories(text):
    value = text.strip()
    value = re.sub('^```(?:json)?\\s*\\n', '', value)
    value = re.sub('\\n```\\s*$', '', value)
    obj = json.loads(value)
    if not isinstance(obj, dict):
        raise ValueError('Memory model must return a JSON object')
    episodic = obj.get('video_descriptions', obj.get('video_description'))
    semantic = obj.get('high_level_conclusions')
    for (name, memories) in [('episodic', episodic), ('semantic', semantic)]:
        if not isinstance(memories, list) or not all((isinstance(x, str) and x.strip() for x in memories)):
            raise ValueError('Expected ' + name + ' memory as list of non-empty strings')
    return (episodic, semantic)
