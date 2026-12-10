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
"""Lazy imports: graph retrieval does not initialize perception models."""
from importlib import import_module

__all__ = ['retrieve', 'face_processing', 'memory_processing', 'memory_processing_qwen', 'prompts', 'videograph', 'voice_processing', 'utils']

def __getattr__(name):
    if name in __all__:
        module = import_module(__name__ + "." + name)
        globals()[name] = module
        return module
    raise AttributeError(name)
