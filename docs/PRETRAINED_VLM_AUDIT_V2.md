# Phase II Pretrained 3D Medical VLM Audit

Audit date: 2026-12-02. Status: **primary encoder selected and remote code audited; weights
not downloaded or executed**.

## Decision

Use M3D-CLIP as the first compute-bounded pretrained baseline, pinned to Hugging Face
revision `8c4555092867c7fa0956329c351247770dbfd467`. It is Apache-2.0, uses a 3D ViT and BERT
aligned on M3D-Cap, and publishes safetensors weights. Its expected single-volume input is
`1 × 32 × 256 × 256`; its upstream repository is approximately 1.19 GB and the safetensors
file approximately 792 MB.

This is an encoder baseline, not yet an executed foundation-model result. Four registered
MRI contrasts will be encoded sequentially by one frozen shared encoder. A small masked
fusion adapter will receive the four embeddings plus explicit modality identities. This
gives the pretrained path the same four contrasts as the modular comparator without
pretending the upstream checkpoint natively performs multi-contrast fusion.

## Security and reproducibility

The upstream quickstart requires `trust_remote_code=True`. We inspected the fixed-revision
configuration and model source. The code defines MONAI ViT/BERT modules and distributed
contrastive loss; it contains no subprocess, shell, socket, arbitrary file access, `eval`,
or `exec` calls. However, its constructor calls `BertModel.from_pretrained` without a pinned
BERT revision. Direct remote-code execution is therefore prohibited.

Phase II will instead use the fixed `model.safetensors` file and an audited local equivalent
of the architecture. The published pickle-format `pretrained_ViT.bin` is disallowed. Before
first inference, the weight file SHA-256 must be recorded in
`configs/pretrained_vlm_v2.toml` and the loader must reject missing or unexpected keys.

Audited fixed-revision source hashes:

| File | SHA-256 |
|---|---|
| `config.json` | `2c9060ca9613233d25b6b19c3f525465402dbc5b1952ce2f4dfe56b5e89edf65` |
| `configuration_m3d_clip.py` | `a1719483256c232fc283ad512337b00d518dd294bcefb3ffa63621a3693f9562` |
| `modeling_m3d_clip.py` | `710a7c3835a07c5b42e7ab9f491ac25b14bff31c8409911014ea00d8ea543c15` |

## Candidate disposition

| Candidate | Decision | Reason |
|---|---|---|
| M3D-CLIP | Primary | Public pinned safetensors, explicit 3D image/text encoders, manageable frozen-encoder path |
| Decipher-MR | Reject for execution | Best MRI-specific scientific match, but pretrained weights are not publicly available |
| Med3DVLM DCFormer-SigLIP | Secondary | Public 0.2B encoder and MIT code, but sparse model card and separate integration stack |
| M3D-LaMed-Phi-3-4B | External inference only | Four-billion-parameter single-volume model is not the compute-bounded four-contrast backbone |

## Remaining gates

1. Free at least 8 GB before downloading the pinned snapshot and at least 20 GB before
   writing a feature cache. The current system disk does not meet the latter gate.
2. Implement the local safetensors-only loader and verify an exact state-dict inventory.
3. Run synthetic and one-development-case CPU smoke tests; record peak memory and time.
4. Extract four-contrast frozen features only for the 337/81 Phase II development subjects.
5. Compare question-only, pretrained answer-only, unconditional spatial auxiliary, and
   question-conditioned grounding under balanced QA.
6. Do not touch the retired 66 subjects, and do not claim a pretrained model was executed
   until checkpoint hashes and output artifacts exist.
