"""Run frozen train_biobert.py with activation checkpointing only.
This runtime-only adjustment trades recomputation for RAM; no changes to the
frozen dataset, model, batch size, learning rate, seeds, epochs, scoring,
validation selection, optimizer, or code checkout.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'repo'/'code'))
import train_biobert
original=train_biobert.make_training_arguments

def memory_safe_arguments(args, *, has_dev):
    resolved=original(args, has_dev=has_dev)
    resolved.gradient_checkpointing=True
    resolved.gradient_checkpointing_kwargs={'use_reentrant':False}
    print('Runtime-only: gradient checkpointing enabled; non-reentrant, preserves RNG state.',flush=True)
    return resolved

train_biobert.make_training_arguments=memory_safe_arguments
train_biobert.main()
