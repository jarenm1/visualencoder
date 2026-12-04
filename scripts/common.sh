# Shared settings for the benchmark scripts. Sourced, not run.

# Spatial holdout: north-east quadrant never appears in training poses.
REGION=(0 0 245 245)
# DINOv3 ViT-L/16 reference encoder (hf: prefix as accepted by visenc --encoders).
DINOV3_L=hf:facebook/dinov3-vitl16-pretrain-lvd1689m
