---
title: AeroClassify
emoji: 🛰️
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
python_version: "3.12"
short_description: Land-use classification of aerial images
startup_duration_timeout: 30m
---

# AeroClassify

Classify aerial images into 21 UC Merced land-use categories with ResNet-50,
EfficientNet-B0 and ViT-B/16, with Grad-CAM explanations.

This Space is built from `deploy/huggingface/` in the project repository by
`deploy/huggingface/stage.py`.
