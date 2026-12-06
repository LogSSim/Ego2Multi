"""Expose the paper and robot preprocessing modules on the same experiment-local package path."""
import os
if os.environ.get('HUMANEGO_PAIRED_RUNTIME')=='1':
    import preprocess
    path='/opt/ego2multi/workspace/code/HumanEgo/repo/preprocess'
    if path not in preprocess.__path__:preprocess.__path__.append(path)
