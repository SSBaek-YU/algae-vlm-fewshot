# algae-vlm-fewshot

Analysis code for the manuscript "Data-scarce identification of cyanobacteria and diatoms with a morphology-informed vision-language model".

The scripts in `scripts/` build the image sets, train the base model, run the few-shot and text-prompt evaluations, and produce the figures and the numbers quoted in the manuscript. Image data, trained weights, prompt files and result files are not included. The diatom images are available from the UDE DIATOMS in the Wild 2024 collection (https://doi.org/10.5281/zenodo.10410655); the cyanobacterial images are available from the corresponding author on reasonable request. Paths at the top of each script point to the local project folder and need to be adjusted.

| Script | Purpose |
|---|---|
| build_v2_cyano.py, build_v2_diatoms.py | base and novel image sets (slide-level split) |
| build_support_pool_v2.py | support pool for the repeated support draws |
| clip_base_ft_v2.py | base training of the image encoder on the 38 base genera |
| clip_novel_eval_v2.py, clip_seedcurve_v2.py | few-shot and text-prompt evaluation (single draw; five replicates) |
| percrop_preds_v2.py | per-image predictions (Figs. 4, 5, 9) |
| write_discriminative_v2.py, build_prompt_table_v2.py | discriminative prompts and Table 2 |
| xai_image_v3.py, xai_image_v4.py, xai_misclass_v3.py | occlusion saliency (Figs. 8, 9) |
| xai_text_v2.py, xai_text_category_v2.py, xai_text_category_bygroup_v2.py | text attribution (Fig. 7) |
| build_seedcurve_figs_v2.py, build_radar_v2.py, build_ident_panel_v2.py, build_species_montage_v3.py | figures |
| results_numbers_v2.py, data_availability_v2.py | numbers quoted in the text and Table 1 |

Requirements: Python 3, PyTorch, the OpenAI CLIP package, NumPy, Pillow, matplotlib, PyYAML, OpenCV.
