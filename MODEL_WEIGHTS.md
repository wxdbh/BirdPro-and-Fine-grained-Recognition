# Model Weights

Large checkpoints are not stored in this GitHub repository.

After downloading the released weight folder, place or symlink it as:

```text
weights/
├── A/
│   └── stage2_pretrain_audio_teacher_audio32/
│       └── Stage2_Audio_Teacher_Distill_checkpoint.pth
└── V/
    ├── stage1_pretrain_visual_vce_noflow_audio32/
    │   └── Stage1_Visual_VCE_NoFlow_checkpoint.pth
    ├── stage1_pretrain_visual_ofm_vce_frame_audio32/
    │   └── Stage1_Visual_OFM_VCE_Frame_checkpoint.pth
    └── stage1_pretrain_visual_ofm_vce_softgate_audio32/
        └── Stage1_Visual_OFM_VCE_SoftGate_checkpoint.pth
```

Optional finetuned checkpoints can be placed under `output/` if you need to
reproduce the exact saved models from previous runs. Training and evaluation
scripts will recreate `output/` and `logs/` automatically.

External pretrained backbones expected by `project_common.sh`:

```text
/public/home/cit_bohandeng/deeplearning/vit_code/ViT-B_16.npz
/public/home/cit_bohandeng/deeplearning/ImageBind-main/.checkpoints/imagebind_huge.pth
/public/home/cit_bohandeng/deeplearning/ImageBind-main/output_imagebind_audio_single/ImageBind_Audio_Single_checkpoint.pth
```
