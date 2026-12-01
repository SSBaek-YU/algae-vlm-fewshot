# algae-vlm-fewshot

Model code for the manuscript "Evaluating image support and morphological descriptions for data-scarce identification of cyanobacteria and diatoms".

The scripts in `scripts/` build the image sets, train the base model, run the few-shot and text-prompt evaluations and the baselines, and compute the attribution analyses. Image data, trained weights, prompt files and result files are not included. The diatom images are available from the UDE DIATOMS in the Wild 2024 collection (https://doi.org/10.5281/zenodo.10410655); the cyanobacterial images are available from the corresponding authors on reasonable request. Paths at the top of each script point to the local project folder and need to be adjusted.

| Script | Purpose |
|---|---|
| build_v2_cyano.py, build_v2_diatoms.py | base and novel image sets (slide-level split) |
| build_support_pool_v2.py | support pool for the repeated support-image selections |
| clip_base_ft_v2.py | base training of the image encoder on the 38 base genera |
| clip_novel_eval_v2.py | few-shot and text-prompt evaluation, single support-image selection |
| clip_seedcurve_v2.py | few-shot and text-prompt evaluation, 5 replicates (freeze and fine-tune regimes) |
| clip_seedcurve_rev1.py | same evaluation with per-image predictions saved; options for the pre-trained encoder without base training, the weight of the text embedding in the anchor, a fixed text component during fine-tuning, training-seed replicates, and support pools limited to 50 images |
| baselines_rev1.py | baselines on the same split and support-image selections: ImageNet ResNet-50 (image prototype and fine-tuned), Tip-Adapter, logistic-regression probe, randomly initialized anchors |
| build_e5b_routine_set.py | image set of the additional benchmark of 6 common diatom genera |
| clip_base_ft_rev1.py | base training with selected genera excluded (encoder of the additional benchmark) |
| percrop_preds_v2.py | per-image predictions |
| xai_text_v2.py | zero-shot accuracy of the prompt variants |
| xai_text_category_bygroup_v2.py | alignment gain per morphological-expression category |
| xai_image_v4.py | occlusion saliency under the 5-shot and 30-shot models |

Requirements: Python 3, PyTorch, torchvision, the OpenAI CLIP package, NumPy, Pillow, matplotlib, PyYAML, OpenCV.
