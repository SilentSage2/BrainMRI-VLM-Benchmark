# Manual Fine-Tuning Track

## Why this track exists

Phase II must include real model adaptation, not only prompt-based inference or a benchmark
wrapper. The goal is to gain defensible experience implementing and diagnosing a pretrained
medical-model fine-tune while keeping the experiment feasible on a single rented GPU.

## Training ladder

The same pretrained M3D-CLIP checkpoint, training split, task heads, preprocessing, and
validation endpoint will be used for three capacity levels:

1. **Frozen linear probe:** freeze the complete 3D encoder and train only the multi-contrast
   adapter and task heads. This establishes whether its representations already transfer.
2. **LoRA:** inject hand-written low-rank updates into the last attention projections while
   retaining the frozen base weights. Train LoRA parameters, the contrast adapter, and heads.
3. **Partial unfreezing:** unfreeze the final encoder block only if LoRA passes the visual-
   dependence and validation gates. This measures whether more capacity is justified.

This is deliberately implemented with plain PyTorch rather than a one-call PEFT trainer.
`src/mri_vlm/finetuning.py` owns freezing, LoRA injection, parameter counting, and delta-only
serialization. The actual M3D module names must be recorded after the local safetensors
architecture passes its strict-load test; target layers may not be guessed.

## What counts as completed experience

- Verify the frozen base receives no gradients and list every trainable tensor.
- Overfit one batch before launching a full run.
- Record loss curves, validation metrics, peak memory, epoch time, and checkpoint hashes.
- Interrupt and resume once from an optimizer/scheduler checkpoint.
- Compare frozen, LoRA, and partial-unfreeze runs under the same split and seed.
- Run shuffled-image and missing-contrast ablations to demonstrate visual dependence.
- Inspect failure cases and retain negative results.

The primary fine-tuning effect is LoRA minus frozen-probe validation balanced accuracy,
followed by a new untouched external test only after model selection. The retired Phase I
66-subject set remains forbidden for training, tuning, or Phase II testing.

## Compute gate

Local CPU execution is limited to unit tests and a one-batch plumbing check. The first real
run should use one 16--24 GB NVIDIA GPU, beginning with 16--32 training subjects and two
epochs. Measure memory and wall time before authorizing the 337-subject run or repeated
seeds. Do not claim that M3D-CLIP was fine-tuned until the pinned weight hash, run manifest,
and learned delta checkpoint exist.
