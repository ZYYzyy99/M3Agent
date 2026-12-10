"""Opt-in overlay loader inherited by each local model worker."""
import os
if os.environ.get('M3_REBENCH_ACTIVE') == '1':
    import importlib.abc
    import importlib.machinery
    import importlib.util
    import pathlib
    import sys
    import rebench_telemetry
    code = pathlib.Path(os.environ['M3_REBENCH_CODE'])

    class OverlayFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            override = code/'instrumented_sources'/pathlib.Path(*fullname.split('.')).with_suffix('.py')
            if override.is_file():
                return importlib.util.spec_from_file_location(fullname, override)
            return None

    sys.meta_path.insert(0, OverlayFinder())
    sys.modules['m3_repro.metrics'] = rebench_telemetry
    if os.environ.get('M3_REBENCH_PARENT_SPAN_ID'):
        rebench_telemetry.CONTEXT.set({'span_id':os.environ['M3_REBENCH_PARENT_SPAN_ID']})
