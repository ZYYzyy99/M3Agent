from rebench_telemetry import measured as _rb_measured, measured_call as _rb_call, measured_subprocess as _rb_subprocess
import base64
import json
import logging
from io import BytesIO
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from .utils.chat_api import parallel_get_embedding
from .utils.chat_qwen import generate_messages, get_response
from .utils.general import validate_and_fix_json
from .prompts import prompt_generate_memory_with_ids_sft
from .memory_processing import parse_video_caption
from m3_repro.schema import decode_memories
from m3_repro.metrics import record
processing_config = json.load(open('configs/processing_config.json'))
logging_level = processing_config['logging']
MAX_RETRIES = processing_config['max_retries']
logger = logging.getLogger(__name__)

@_rb_measured('memory_context_prepare')
def generate_video_context(base64_frames, faces_list, voices_list, video_path=None, faces_input='face_only'):
    face_frames = []
    face_only = []
    for (char_id, faces) in faces_list.items():
        if len(faces) == 0:
            continue
        face = faces[0]
        frame_id = face['frame_id']
        frame_base64 = base64_frames[frame_id]
        frame_bytes = base64.b64decode(frame_base64)
        frame_img = Image.open(BytesIO(frame_bytes))
        draw = ImageDraw.Draw(frame_img)
        bbox = face['bounding_box']
        draw.rectangle([(bbox[0], bbox[1]), (bbox[2], bbox[3])], outline=(0, 255, 0), width=4)
        buffered = BytesIO()
        frame_img.save(buffered, format='JPEG')
        frame_base64 = base64.b64encode(buffered.getvalue()).decode()
        face_frames.append((f'<face_{char_id}>:', frame_base64))
        face_only.append((f'<face_{char_id}>:', face['extra_data']['face_base64']))
    if faces_input == 'face_only':
        faces_input = face_only
    elif faces_input == 'face_frames':
        faces_input = face_frames
    else:
        raise ValueError(f'Invalid face input: {faces_input}')
    num_faces = len(faces_input)
    if num_faces == 0:
        logger.warning('No qualified faces detected')
    if logging_level == 'DETAIL' and num_faces > 0:
        num_rows = (num_faces + 2) // 3
        (_, axes) = plt.subplots(num_rows, 3, figsize=(15, 5 * num_rows))
        axes = axes.ravel()
        for (i, face_pic) in enumerate(faces_input):
            img_bytes = base64.b64decode(face_pic[1])
            img_array = np.array(Image.open(BytesIO(img_bytes)))
            axes[i].imshow(img_array)
            axes[i].set_title(face_pic[0])
            axes[i].axis('off')
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')
        plt.tight_layout()
        plt.show()
    voices_input = {}
    for (id, voices) in voices_list.items():
        if len(voices) == 0:
            continue
        voices_input[f'<voice_{id}>'] = [{'start_time': voice['start_time'], 'end_time': voice['end_time'], 'asr': voice['asr']} for voice in voices]
    num_voices = len(voices_input)
    if num_voices == 0:
        logger.warning('No qualified voices detected')
    if logging_level == 'DETAIL' and num_voices > 0:
        logger.debug(f'Diarized dialogues: {voices_input}')
    video_context = [{'type': 'video_base64/mp4', 'content': video_path}, {'type': 'text', 'content': 'Face features:'}, {'type': 'images/jpeg', 'content': faces_input}, {'type': 'text', 'content': 'Voice features:'}, {'type': 'text', 'content': json.dumps(voices_input)}]
    return video_context

def generate_all_memories(video_context, model_type='sft'):
    input = [{'type': 'text', 'content': prompt_generate_memory_with_ids_sft}] + video_context
    messages = generate_messages(input)
    last_error = None
    for attempt in range(MAX_RETRIES):
        memories_string = get_response(messages)[0]
        try:
            return decode_memories(memories_string)
        except (ValueError, TypeError) as exc:
            last_error = exc
            record('memory_schema', ok=False, attempt=attempt + 1, error_type=type(exc).__name__)
    raise ValueError('Memory output failed schema validation') from last_error

def generate_memories(base64_frames, faces_list, voices_list, video_path, model_type='sft'):
    video_context = generate_video_context(base64_frames, faces_list, voices_list, video_path)
    (episodic_memories, semantic_memories) = generate_all_memories(video_context, model_type)
    return (episodic_memories, semantic_memories)

def process_memories(video_graph, memory_contents, clip_id, type='episodic'):
    from m3_repro.embeddings import ensure_graph_embedding, encode_documents
    ensure_graph_embedding(video_graph, initialize=True)

    def get_memory_embeddings(memory_contents):
        embeddings = encode_documents(memory_contents)[0]
        return embeddings

    def insert_memory(video_graph, memory, type='episodic'):
        new_node_id = video_graph.add_text_node(memory, clip_id, type)
        entities = parse_video_caption(video_graph, memory['contents'][0])
        for entity in entities:
            video_graph.add_edge(new_node_id, entity[1])

    @_rb_measured('graph_update')
    def update_video_graph(video_graph, memories, type='episodic'):
        if type == 'episodic':
            for memory in memories:
                insert_memory(video_graph, memory, type)
        elif type == 'semantic':
            for memory in memories:
                entities = parse_video_caption(video_graph, memory['contents'][0])
                if len(entities) == 0:
                    insert_memory(video_graph, memory, type)
                    continue
                positive_threshold = 0.85
                negative_threshold = 0
                node_id = entities[0][1]
                related_nodes = video_graph.get_connected_nodes(node_id, type=['semantic'])
                create_new_node = True
                for node_id in related_nodes:
                    related_node_entities = parse_video_caption(video_graph, video_graph.nodes[node_id].metadata['contents'][0])
                    embedding = video_graph.nodes[node_id].embeddings[0]
                    if all((entity in related_node_entities for entity in entities)):
                        similarity = np.dot(memory['embeddings'][0], embedding) / (np.linalg.norm(memory['embeddings'][0]) * np.linalg.norm(embedding))
                        if similarity > positive_threshold:
                            video_graph.reinforce_node(node_id)
                            create_new_node = False
                        elif similarity < negative_threshold:
                            video_graph.weaken_node(node_id)
                            create_new_node = False
                if create_new_node:
                    insert_memory(video_graph, memory, type)
    memories_embeddings = get_memory_embeddings(memory_contents)
    memories = []
    for (memory, embedding) in zip(memory_contents, memories_embeddings):
        memories.append({'contents': [memory], 'embeddings': [embedding]})
    update_video_graph(video_graph, memories, type)
