MIRAGE Small 5D FP32 128×128 and its PyTorch golden output are included in Git.

BaryIR 5D FP32 128×128 is also converted and validated locally. Its 216 MB
TFLite file exceeds GitHub's ordinary Git file limit, so it is excluded from
Git. Recreate it using `tools/export_baryir.py --bundle-android` after restoring
the pinned BaryIR source and downloading the official 5D checkpoint. A local
APK built with that asset contains both models; a fresh source clone contains
MIRAGE until BaryIR is restored. APKs and large models can be attached to a
GitHub Release when publication is authorized.
