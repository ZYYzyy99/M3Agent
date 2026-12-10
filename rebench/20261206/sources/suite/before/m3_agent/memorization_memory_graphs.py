# Copyright (2025) Bytedance Ltd. and/or its affiliates

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import json
import logging
import argparse
import glob
from pathlib import Path
from m3_repro.metrics import timed
import pickle
import time
from m3_repro.checkpoints import (atomic_json, build_signature, restore_checkpoint,
    save_checkpoint, memory_input_signature, load_memory_cache)

from mmagent.videograph import VideoGraph
from mmagent.utils.video_processing import process_video_clip
from mmagent.face_processing import process_faces
from mmagent.voice_processing import process_voices
from mmagent.memory_processing_qwen import process_memories, generate_memories, generate_video_context

logger = logging.getLogger(__name__)
processing_config = json.load(open("configs/processing_config.json"))
memory_config = json.load(open("configs/memory_config.json"))

preprocessing = []

def process_segment(
    video_graph,
    base64_video,
    base64_frames,
    base64_audio,
    clip_id,
    sample,
    clip_path
):
    save_path = sample.get("intermediate_outputs") or sample["intermediate_path"]
    os.makedirs(save_path, exist_ok=True)
    
    with timed('voice_processing', clip_id=clip_id):
        id2voices = process_voices(
            video_graph,
            base64_audio,
            base64_video,
            save_path=os.path.join(save_path, f"clip_{clip_id}_voices.json"),
            preprocessing=[],
        )

    with timed('face_processing', clip_id=clip_id):
        id2faces = process_faces(
            video_graph,
            base64_frames,
            save_path=os.path.join(save_path, f"clip_{clip_id}_faces.json"),
            preprocessing=[],
        )

    context = generate_video_context(base64_frames, id2faces, id2voices, clip_path)
    input_signature = memory_input_signature(context, clip_path)
    cache_path = Path(save_path)/f'clip_{clip_id}_memories.json'
    cached = load_memory_cache(cache_path, input_signature)
    if cached is None:
        with timed('memory_generation', clip_id=clip_id):
            episodic_memories, semantic_memories = generate_memories(
                base64_frames, id2faces, id2voices, clip_path)
        atomic_json(cache_path, {'episodic':episodic_memories,'semantic':semantic_memories,
                                'input_signature':input_signature})
    else:
        episodic_memories, semantic_memories = cached
    with timed('memory_embedding_and_graph_update', clip_id=clip_id):
        process_memories(video_graph, episodic_memories, clip_id, type="episodic")
    with timed('memory_embedding_and_graph_update', clip_id=clip_id):
        process_memories(video_graph, semantic_memories, clip_id, type="semantic")

def streaming_process_video(video_graph, sample):
    """Process video segments at specified intervals with given fps.

    Args:
        video_graph (VideoGraph): Graph object to store video information
        video_path (str): Path to the video file or directory containing clips
        interval_seconds (float): Time interval between segments in seconds
        fps (float): Frames per second to extract from each segment

    Returns:
        None: Updates video_graph in place with processed segments
    """
    clips = sorted((str(p) for p in Path(sample["clip_path"]).iterdir() if p.is_file() and p.stem.isdecimal() and p.suffix.lower() in (".mp4", ".mov", ".webm")), key=lambda p: int(Path(p).stem))
    if not clips:
        raise ValueError("No numeric video clips found")
    signature = build_signature(sample)
    video_graph, last_completed = restore_checkpoint(sample, video_graph, signature)
    from m3_repro.embeddings import ensure_graph_embedding
    ensure_graph_embedding(video_graph, initialize=True)
    started = time.monotonic()
    for clip_path in clips:
        clip_id = int(clip_path.split("/")[-1].split(".")[0])
        if clip_id <= last_completed:
            continue
        with timed('video_decode', clip_id=clip_id):
            base64_video, base64_frames, base64_audio = process_video_clip(clip_path, fps=processing_config["fps"])

        # Process frames for this interval
        if base64_frames:
            process_segment(
                video_graph,
                base64_video,
                base64_frames,
                base64_audio,
                clip_id,
                sample,
                clip_path
            )
        with timed('graph_checkpoint', clip_id=clip_id):
            save_checkpoint(sample, video_graph, clip_id, len(clips), signature, started=started)
    
    video_graph.refresh_equivalences()
    target = Path(sample["mem_path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    with temporary.open("wb") as f:
        pickle.dump(video_graph, f)
    temporary.replace(target)
    atomic_json(target.parent/'build_progress.json', {'stage':'memorize','status':'complete',
        'completed_clips':len(clips), 'total_clips':len(clips), 'nodes':len(video_graph.nodes),
        'edges':len(video_graph.edges), 'signature':signature, 'updated_at_unix':time.time()})
    return video_graph

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", type=str, default="data/data.jsonl")
    args = parser.parse_args()
    video_inputs = []
    
    with open(args.data_file, "r") as f:
        for line in f:
            sample = json.loads(line)
            if not os.path.exists(sample["mem_path"]):
                video_graph = VideoGraph(**memory_config)
                streaming_process_video(video_graph, sample)
