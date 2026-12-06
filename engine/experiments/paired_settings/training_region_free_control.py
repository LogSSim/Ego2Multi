"""Check the unchanged free policy on its training embodiment with the relocated hoop."""
import time
import cv2,torch
import diagnose_lemon_stack as diagnose
import lemon_data
from settings import OUT,read
root=OUT/'lemon_stack_diagnosis_20261203/training_region/lemon'
while not (root/'reference.json').exists():time.sleep(2)
assert read(root/'reference.json')['passed']
diagnose.DIAG=root
diagnose.BANK_LEMON=root/'lemon100.json'
lemon_data.SCENE=root/'scene'
cv2.setNumThreads(1);torch.set_num_threads(2);torch.set_float32_matmul_precision('high');torch.manual_seed(0)
diagnose.run_free_lemon('fixed','ours')
