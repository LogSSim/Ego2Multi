"""Prepare the shared Stack checkpoint input links ahead of concurrent tests."""

from types import SimpleNamespace

from eval_setting2_stack import METHODS, adapter_inputs
from settings import read, write


for method in METHODS:
    identity, source, checkpoint = adapter_inputs(SimpleNamespace(method=method), read, write)
    print(identity, source, checkpoint)
