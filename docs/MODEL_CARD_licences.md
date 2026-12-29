# Licence register: pre-trained weights and public data (task 8, "Can we sell this?")

**This is not legal advice.** It lists what each source says about itself, where we use it, and whether that
clearly allows commercial use. The rule for the verdict column:

* **yes**: the licence text I read says commercial use is allowed (attribution may be required).
* **no**: the licence or terms say non-commercial / research only.
* **ask a lawyer**: anything else. Missing licence, conflicting statements, a licence on the weights but not on the
  training images, share-alike that may reach the model, terms I could only read second-hand. **Unclear is never
  "yes".**

Every source was re-checked on **2026-12-23** (the "Checked" column). Crop counts come from the committed manifests
`training/data/{phone,restraint}_manifest.jsonl`, counted on 2026-12-23 with a short script (records without an
`excluded` key). The phone and restraint model cards should link here (see "Follow-ups").

## Bottom line

**Today neither trained model can be called cleared for sale.** Both start from torchvision ImageNet weights, and the
default person detector (YOLOX) was trained on COCO. Both are "ask a lawyer". The cheapest clean path is in
"What would make it sellable" below. Until then the model cards and `model_table.py` keep saying "research / demo
only", which is what they already say.

## 1. Pre-trained weights

| # | Item | Used where | Licence (what the source says) | Link | Checked | Commercial use | Replacement if risky |
|---|---|---|---|---|---|---|---|
| W1 | torchvision `MobileNet_V3_Small_Weights.IMAGENET1K_V1` (`mobilenet_v3_small-047dcff4.pth`) | `training/train/common.py` `make_model()`: the starting point of the restraint and phone classifiers | torchvision code BSD-3-Clause. No licence is stated for the weights. The docs say the models "may have their own licenses or terms and conditions derived from the dataset used for training" and "It is your responsibility to determine whether you have permission". Training data is ImageNet-1k (row D1: non-commercial research and education only) | https://docs.pytorch.org/vision/stable/models.html | 2026-12-23 | ask a lawyer | (a) Train from scratch: `make_model(k, pretrained=False)` already exists. No third-party weights, but expect worse real accuracy, so measure it on real val with image counts. (b) Pre-train MobileNetV3-Small ourselves on Mitsua color-multi-fractal-db-1k (row R1, CC BY 4.0, says commercial use is fine), then fine-tune as today. Swapping to another ImageNet backbone (timm, Keras, EfficientNet) does **not** help: same ImageNet question |
| W2 | Our `restraint_classifier.onnx` (run `r3_hardneg`) | App, strictness-only (`backend/app/vision/restraint.py`) | Fine-tuned from W1, so it carries W1's question. Its real training crops include CC BY-SA Commons photos (D6), and its synthetic crops use background patches cut from all 7 demo clips, including the Pexels clips (D9, D10) | https://docs.pytorch.org/vision/stable/models.html | 2026-12-23 | ask a lawyer | Retrain once W1, D6 and D10 are resolved: clean init (W1 replacement), drop or clear the CC BY-SA crops, and backgrounds only from procedural textures or cleared clips |
| W3 | Our `phone_classifier.onnx` (run `p1`) | App, additive-only (`backend/app/vision/phone_classifier.py`) | Fine-tuned from W1. Its train and val crops are Open Images only (6,814 + 1,343 crops, row D3, which is fine). Clip crops are only in its test split | https://docs.pytorch.org/vision/stable/models.html | 2026-12-23 | ask a lawyer | Retrain from a clean init (W1 replacement). The data side is already clean, so the init is the only blocker |
| W4 | YOLOX-Nano `yolox_nano.onnx` (release 0.1.1rc0) | App: default person and loose-article detector. Offline: `training/data/extract_clips.py` (rider crops), `training/synth/bg_patches.py` (masks people out of backgrounds), `training/eval/eval_clips.py` | Repo is Apache-2.0. The repo page states no separate licence for the released weights. The repo's results are on COCO (row D2), so the weights are almost certainly COCO-trained, but the page does not state it for these files | https://github.com/Megvii-BaseDetection/YOLOX | 2026-12-23 | ask a lawyer | Ask counsel first: the code licence is permissive and this may well be fine. If not: retrain YOLOX (Apache-2.0 code) on boxes with a known commercial licence (Open Images CC BY 2.0 images + CC BY 4.0 boxes, our own footage). That is a large CPU job. **Do not** switch to Ultralytics YOLO: AGPL-3.0 or a paid licence |
| W5 | YOLOX-S `yolox_s.onnx` (release 0.1.1rc0) | App: optional, only if Nano is missing | Same as W4 | https://github.com/Megvii-BaseDetection/YOLOX | 2026-12-23 | ask a lawyer | Same as W4, or remove it (it is optional) |
| W6 | MediaPipe Pose Landmarker lite `pose_landmarker_lite.task` (float16/1) | App: optional rider keypoints and the wrist crops for the phone classifier (`backend/app/vision/pose.py`, `augment.wrist_crop_regions`). Offline: `training/data/extract_clips.py` wrist crops | Google's Pose Landmarker page states **no** licence. The model card it links (Hugging Face `litert-community`) lists `apache-2.0` and says this is "Stated as Apache License, Version 2.0 in the bundled upstream Google model-card PDF". It describes the training data as "Real-world consented in-the-wild AR images (30K) and fitness pose datasets (85K)". I could not extract text from Google's own PDF, so the Apache-2.0 statement is second-hand | https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker | 2026-12-23 | ask a lawyer | Probably easy to settle: a person opens https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf and checks the licence line. If it says Apache-2.0, this row becomes "yes". Fallback if not: the app already runs without it (`BBoxHeuristicPose`), but the phone classifier then has no wrist crops |

## 2. Public datasets (used directly or inside a weight)

| # | Item | Used where (crops, all splits) | Licence (what the source says) | Link | Checked | Commercial use | Replacement if risky |
|---|---|---|---|---|---|---|---|
| D1 | ImageNet-1k (ILSVRC 2012) | Not used directly. Inside W1 | Terms of access: "Researcher shall use the Database only for non-commercial research and educational purposes", and a for-profit employer "shall also be bound by these terms". image-net.org refused the connection today, so this is quoted from the Hugging Face copy of the same terms | https://huggingface.co/datasets/ILSVRC/imagenet-1k | 2026-12-23 | no | Never use the images directly. For the weights, see W1 |
| D2 | COCO 2017 | Not used directly. Inside W4 / W5 | Annotations CC BY 4.0. COCO does not own the image copyright: use of the images must follow the Flickr terms of use, and the photos carry mixed per-image licences. The terms section of cocodataset.org did not render for me, so this is from secondary copies of the terms | https://cocodataset.org/#termsofuse | 2026-12-23 | ask a lawyer | Never use the images directly. For the detector weights, see W4 |
| D3 | Open Images V7 images | Phone: 9,022 crops (train 6,814, val 1,343, test 865). Restraint: 591 coaster crops | "The images are listed as having a CC BY 2.0 license", and Google makes "no representations or warranties regarding the license status of each image" and says to "verify the license for each image yourself". Per-image author and licence are recorded in our manifests | https://github.com/openimages/dataset/blob/main/READMEV2.md | 2026-12-23 | yes | CC BY 2.0 allows commercial use with attribution. Keep the per-image attribution. Google gives no warranty, so spot-check some per-image licences on Flickr before selling |
| D4 | Open Images V7 box annotations | Labels for the `open_images_bbox` phone crops | "The annotations are licensed by Google Inc. under CC BY 4.0 license." | https://github.com/openimages/dataset/blob/main/READMEV2.md | 2026-12-23 | yes | Attribution to Google (in the model card) |
| D5 | Wikimedia Commons photos, attribution-only or free: CC BY 4.0 (860), CC BY 2.0 (225), CC BY 2.5 (37), CC BY 3.0 (14), "Attribution" (8), Public domain (118), CC0 (39) | Restraint: 1,301 crops | Per file, read from the Commons API by `training/data/fetch_commons.py` and stored per crop. The 8 "Attribution" crops are all Plopsaland "Time Traveler" photos; I opened one file page (A01) and it says "Redistribution, derivative work, commercial use, and all other use is permitted" with attribution | https://commons.wikimedia.org/wiki/File:Plopsaland_De_Panne_-_Time_Traveler_(A01).JPG | 2026-12-23 | yes | Keep the per-crop attribution. The 8 "Attribution" records have no `license_url` in the manifest (message for Ryan) |
| D6 | Wikimedia Commons photos, share-alike: CC BY-SA 4.0 (267), CC BY-SA 3.0 (172), CC BY-SA 2.0 (86), CC BY-SA 2.5 (2) | Restraint: 527 crops (351 of them in train) | CC BY-SA allows commercial use, but adaptations must be shared under the same licence. Whether a model trained on the photos is an "adaptation" is not settled | https://creativecommons.org/licenses/by-sa/4.0/ | 2026-12-23 | ask a lawyer | Train without them and measure the cost on real val (the trainer could skip records by licence; the manifest itself is Ryan's), or replace them with CC BY / CC0 photos or our own footage |
| D7 | Demo clips, CC BY 3.0: `cc_ttd_prestage`, `cc_i305_station` (Canobie Coaster, via Commons, licence-reviewed YouTube CC BY) | Phone: 74 crops (test only). Restraint: 236 crops (test only). Also background patches (D10) | CC BY 3.0, recorded in `data/clips/manifest.json` and each clip's `.LICENSE.txt` | https://creativecommons.org/licenses/by/3.0/ | 2026-12-23 | yes | Attribution as in `docs/DATA_SOURCES.md` |
| D8 | Demo clip, CC BY-SA 4.0: `cc_gatekeeper_dispatch` (Gregory Varnum, via Commons) | Phone: 38 crops (test only). Restraint: 54 crops (test only). Also background patches (D10) | CC BY-SA 4.0 (share-alike, as D6). Commons also flags personality rights on this file | https://commons.wikimedia.org/wiki/File:Cedar_Point_GateKeeper_first_hill_(1964).ogv | 2026-12-23 | ask a lawyer | Keep it as a test / demo clip only and do not train on its frames (true today, except background patches, D10). Replace with our own consented footage |
| D9 | Demo clips, Pexels License: `cc_sf_cablecar_boarding`, `cc_subway_phones`, `cc_phone_in_hand`, `cc_bleachers_rows` | Phone: 382 crops (test only). Also background patches (D10) | The Pexels License allows free use and modification. It does not mention AI. But the Pexels Terms of Service (last updated October 20th, 2026), section 8, ban automated collection and scraping for unauthorised purposes "including without limitation for machine learning purposes", and say "Bulk, large-scale or systematic copying of Content is strictly prohibited unless explicit permission has been granted by us." We downloaded 4 files one at a time, but we do use them for machine learning | https://www.pexels.com/terms-of-service/ | 2026-12-23 | ask a lawyer | Ask Pexels for written permission, or replace with our own consented footage (Ryan's filming days) or MEVA (row R2, CC BY 4.0, consented actors). Showing the clips in the demo is a separate question from training on them |
| D10 | Person-free background patches `data/synth/bg/*.jpg` (`training/synth/bg_patches.py`) | Restraint synthetic crops: backgrounds and, from round r3, "photo textures" | Cut from all 7 demo clips, so they carry the licences of D7, D8 and D9 | https://www.pexels.com/terms-of-service/ | 2026-12-23 | ask a lawyer | Rebuild the patches from the CC BY 3.0 clips (D7) only, or from our own footage, or use procedural backgrounds only (the renderer already has them). Then retrain the restraint model |
| D11 | Procedural synthetic crops (`training/synth/restraint_synth.py`, without D10 patches) | Restraint training | Our own code and our own random drawings. No third-party images | https://github.com/cam123-cpu/Theme-Park-CV/blob/main/training/synth/restraint_synth.py | 2026-12-23 | yes | - |
| D12 | Our own filmed seats (mock seat), licence text in the manifests: `own footage, consented` | Restraint, belt and phone training and tests, once filmed. None yet | own footage, consented. We film it ourselves, and everyone in view signs the form in `docs/FILMING.md`. The form has to allow the use: read it again before anything is sold | https://github.com/cam123-cpu/Theme-Park-CV/blob/main/docs/FILMING.md | 2026-12-28 | ask a lawyer | Film again with a consent form that names commercial use. Delete the pictures of anyone who takes back their consent, and train again |

## 3. Software we ship or train with

Read from the installed package metadata in both venvs on 2026-12-23. These are the code licences only.

| # | Item | Used where | Licence (package metadata) | Link | Checked | Commercial use | Replacement if risky |
|---|---|---|---|---|---|---|---|
| L1 | torch 2.15.0 (CPU) | Training only | Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND MIT AND others (all permissive) | https://pypi.org/project/torch/ | 2026-12-23 | yes | - |
| L2 | torchvision 0.29.2 (code only; the weights are W1) | Training only | BSD | https://pypi.org/project/torchvision/ | 2026-12-23 | yes | - |
| L3 | onnx 1.23.2 | Training (export) | Apache-2.0 | https://pypi.org/project/onnx/ | 2026-12-23 | yes | - |
| L4 | onnxruntime 1.32.0 | App and training | MIT | https://pypi.org/project/onnxruntime/ | 2026-12-23 | yes | - |
| L5 | opencv-python-headless 5.1.0.95 | App and training | Apache 2.0 | https://pypi.org/project/opencv-python-headless/ | 2026-12-23 | yes | - |
| L6 | mediapipe 1.4.0 (the library; the model is W6) | App (optional) | Apache 2.0 | https://pypi.org/project/mediapipe/ | 2026-12-23 | yes | - |
| L7 | numpy 2.5.x, scikit-learn 1.10.0, matplotlib 3.11.2 | Training and app | BSD-3-Clause (numpy also 0BSD, MIT, Zlib, CC0-1.0), BSD-3-Clause, matplotlib licence (PSF-style) | https://pypi.org/project/numpy/ | 2026-12-23 | yes | - |

## 4. Suggested replacements (checked, not used yet)

| # | Item | Used where | Licence (what the source says) | Link | Checked | Commercial use | Replacement if risky |
|---|---|---|---|---|---|---|---|
| R1 | Mitsua color-multi-fractal-db-1k (formula-made fractal images, no people) | Not used. Candidate pre-training set to replace W1 | CC BY 4.0. The card says "You can pretrain vision transformers without worrying about dataset licensing for commercial use." | https://huggingface.co/datasets/Mitsua/color-multi-fractal-db-1k | 2026-12-23 | yes | - (attribution needed; the original FractalDB weights have no stated licence, so train our own) |
| R2 | MEVA (scripted, consented actors, CCTV-like video with phone activities) | Not used. Candidate to replace D9 for phones | "All MEVA data is available for use under a CC BY-4.0 license." | https://mevadata.org/ | 2026-12-23 | yes | - (attribution; it shows real people, so never commit crops) |

Known traps for later (from research notes, not re-checked today, so not verdicts): Ultralytics YOLO and
AlbumentationsX (2.0.9 and later) are AGPL-3.0, Apple MobileCLIP is research-only, SVIRO / TICaM are CC BY-NC-SA,
Places365 images are research-only.

## What would make it sellable (cheapest first)

1. A person reads Google's BlazePose model-card PDF (W6). If it says Apache-2.0, W6 becomes "yes".
2. Counsel answers three questions: does the ImageNet restriction reach weights trained on it (W1)? Is the
   Apache-2.0 YOLOX release usable given COCO (W4)? Does CC BY-SA reach a trained model (D6, D8)?
3. If W1 is "no": train both classifiers from scratch or from fractal pre-training (R1) and compare against the
   ImageNet init on real val, with image counts. A worse model is a fine result to report.
4. Replace the Pexels clips (D9) and their background patches (D10) with our own consented footage, or get written
   permission from Pexels.

## Not covered here

* **People in the images.** Copyright licences do not clear personality, privacy or data-protection rights (Open
  Images, Commons and the clips all show real people; `docs/DATA_SOURCES.md` already says this for the clips).
  That needs its own legal review before any sale.
* **Patents.** Camera-based restraint checks on rides are a patented area (research notes mention a Disney filing;
  not verified). A freedom-to-operate search is a lawyer's job.
* Our own footage and consent forms (Ryan's area) are not public datasets and are not listed.

## Follow-ups

* Once task 5 is merged, the "Licenses" sections of `docs/MODEL_CARD_phone.md` and `docs/MODEL_CARD_restraint.md`
  should link to this file (kept separate now to avoid merge conflicts with task 5).
* Ryan: the 8 Commons records with licence "Attribution" (Plopsaland "Time Traveler") have no `license_url`.
* `backend/tests/models/test_licence_register.py` fails if a new pinned model, a new torchvision weight enum, a new
  manifest licence or a new demo clip appears without a row here, or if any row that relies on ImageNet says "yes".
