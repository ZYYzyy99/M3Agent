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
import json
import logging
import torch
import os
import time
from m3_repro.config import load_config, ConfigurationError
from m3_repro.metrics import record
from m3_repro.generation_memory import last_token_logits
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration, GenerationConfig
from qwen_omni_utils import process_mm_info

# Configure logging
logger = logging.getLogger(__name__)

processing_config = json.load(open("configs/processing_config.json"))
temp = processing_config["temperature"]
MAX_RETRIES = processing_config["max_retries"]
processor, thinker = None, None

def get_response(messages):
    """Get chat completion response from specified model.

    Args:
        model (str): Model identifier
        messages (list): List of message dictionaries

    Returns:
        tuple: (response content, total tokens used)
    """
    global thinker, processor
    cfg = load_config()['memory']
    if thinker is None:
        if os.environ.get('M3_GPU_SELECTION_VALIDATED') != '1':
            raise ConfigurationError('Select idle GPUs with run.sh and M3_GPU_UUIDS first')
        begin_load = time.perf_counter()
        max_memory = {i: str(cfg['max_memory_gib_per_gpu'])+'GiB' for i in range(torch.cuda.device_count())}
        thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            cfg["checkpoint"],
            torch_dtype=torch.bfloat16,
            device_map=cfg["device_map"],
            max_memory=max_memory,
            local_files_only=True,
            attn_implementation=cfg["attention_implementation"],
        )
        thinker.eval()
        processor = Qwen2_5OmniProcessor.from_pretrained(cfg["checkpoint"], local_files_only=True)
        record("memory_model_load", seconds=time.perf_counter()-begin_load, device_map={k:str(v) for k,v in thinker.hf_device_map.items()})
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    begin_inference = time.perf_counter()
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    generation_config = GenerationConfig(pad_token_id=151643, bos_token_id=151644, eos_token_id=151645)
    
    USE_AUDIO_IN_VIDEO = True
    audios, images, videos = process_mm_info(messages, use_audio_in_video=USE_AUDIO_IN_VIDEO)
    inputs = processor(text=text, audios=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=USE_AUDIO_IN_VIDEO)
    inputs = inputs.to(thinker.device).to(thinker.dtype)

    # Inference: Generation of the output text and audio
    with torch.no_grad():
        try:
            with last_token_logits(thinker.lm_head) as projection:
                generation = thinker.generate(**inputs, generation_config=generation_config, use_audio_in_video=USE_AUDIO_IN_VIDEO, max_new_tokens=cfg["max_new_tokens"], do_sample=True, temperature=temp)
        except Exception as exc:
            record('memorization_inference', ok=False, seconds=time.perf_counter()-begin_inference,
                   input_tokens=int(inputs.input_ids.shape[1]), output_tokens=None, total_tokens=None,
                   error_type=type(exc).__name__)
            raise
        generate_ids = generation[:, inputs.input_ids.size(1):]
        response = processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        token_count = len(generation[0])
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)
        record('memorization_inference', ok=True, seconds=time.perf_counter()-begin_inference,
               input_tokens=int(inputs.input_ids.shape[1]), output_tokens=int(generate_ids.shape[1]),
               total_tokens=token_count, output_projection=projection,
               peak_allocated_bytes={str(i):torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())},
               peak_reserved_bytes={str(i):torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())})
        
    # Clean up
    del generation
    del generate_ids
    del inputs
    torch.cuda.empty_cache()
    
    return response, token_count

def generate_messages(inputs):
    """Generate message list for chat completion from mixed inputs.

    Args:
        inputs (list): List of input dictionaries with 'type' and 'content' keys
        type can be:
            "text" - text content
            "image/jpeg", "image/png" - base64 encoded images
            "video/mp4", "video/webm" - base64 encoded videos
            "video_url" - video URL
            "audio/mp3", "audio/wav" - base64 encoded audio
        content should be a string for text,
        a list of base64 encoded media for images/video/audio,
        or a string (url) for video_url
        inputs are like: 
        [
            {
                "type": "video_base64/mp4",
                "content": <base64>
            },
            {
                "type": "text",
                "content": "Describe the video content."
            },
            ...
        ]

    Returns:
        list: Formatted messages for chat completion
    """
    messages = []
    content = []
    for input in inputs:
        if not input["content"]:
            logger.warning("empty content, skip")
            continue
        if input["type"] == "text":
            content.append({"type": "text", "text": input["content"]})
        elif input["type"] in ["images/jpeg", "images/png"]:
            img_format = input["type"].split("/")[1]
            if isinstance(input["content"][0], str):
                content.extend(
                    [
                        {
                            "type": "image",
                            "image": f"data:image;base64,{img}",
                        }
                        for img in input["content"]
                    ]
                )
            else:
                for img in input["content"]:
                    content.append({
                        "type": "text",
                        "text": img[0],
                    })
                    content.append({
                        "type": "image",
                        "image": f"data:image;base64,{img[1]}"
                    })
        elif input["type"] in ["video_url", "video_base64/mp4", "video_base64/webm"]:
            content.append(
                {
                    "type": "video",
                    "video": input["content"],
                }
            )
        else:
            raise ValueError(f"Invalid input type: {input['type']}")
    messages.append({"role": "user", "content": content})
    return messages
