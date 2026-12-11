# Calibrated Iterative Annotation Repair for Cell Segmentation in Digital Pathology

This repository accompanies our MIDL 2027 submission. The method repairs noisy cell annotations over several rounds. In each round, nnU-Net is trained on the current labels, a formula proposer (a large language model or blind formula search) supplies ranking formulas over 27 training-dynamics and spatial-context features, and the formula with the highest edit precision on a small calibration subset with clean labels chooses which pixels to edit. A break-even precision derived from the foreground Dice coefficient tells the loop when to stop.

On six synthetic noise variants of the Lizard dataset, repair with the LLM proposer raises the mean model Dice of the retrained nnU-Net on the clean test set from 77.32% to 81.18%, and the mean label Dice of the training annotations from 81.57% to 87.44%. With blind search as the proposer, the same loop reaches a mean model Dice of 81.08% and a mean label Dice of 87.34%. For comparison, the strongest of the eight published noisy-label methods we ran (NCE+NMAE) reaches a mean model Dice of 79.40%.

## Status

The repository is being released in stages. It currently holds the repair loop as a Python package (`annotation_repair`), every number behind the paper's tables and its rounds figure, the per-variant settings, and the 1,440 formulas the LLM proposed, together with scripts that rebuild the tables and the figure from these files on a CPU. The noise generators and the patch list are in `data_prep/`, and the nnU-Net training setup, the baselines and the remaining data scripts will follow (see [Data](#data)).

## Rebuilding the paper's tables and figure

Neither script needs the dataset or a GPU. The table script uses only the Python standard library, while the figure script also needs matplotlib.

```bash
python scripts/make_tables.py      # -> outputs/tables/*.tex
python scripts/make_figures.py     # -> outputs/figures/fig_rounds_label_model.pdf
```

| Output | Paper |
|---|---|
| `baselines.tex` | Table 1, model Dice of our method and the published noisy-label methods |
| `label_quality.tex` | Table 2, label Dice and edit precision at the stopping round |
| `settings.tex` | Table 4, edit direction, break-even precision and stopping round |
| `ablation.tex` | Table 5, model Dice of the ablation chains |
| `proposers.tex` | Table 6, fixed-pool replay with different formula proposers |
| `policy_replay.tex` | Table 7, fixed-pool replay of re-selected and frozen policies |
| `fig_rounds_label_model.pdf` | Label Dice and model Dice over correction rounds 0 to 10 |

The tables print `\rankfirst` and `\ranksecond` around the best and second-best values, which the paper defines as red and blue.

## Running the repair loop

Install the package with `pip install -e .` (add `.[llm]` for the LLM proposer, which needs vLLM and a GPU, and `.[dev]` for the tests). A round works on three inputs.

| Input | Format |
|---|---|
| Label set | A directory of class-index PNGs, one per training patch named `<image_id>.png`, 512 by 512, with 0 for background, 1 to 6 for the cell classes and 255 for ignore |
| Checkpoint logs | One file per checkpoint (`epoch_010.npz` to `epoch_100.npz`) from the model trained on the current labels, holding the pixels that are not confidently correct (see `annotation_repair/dynamics.py` for the fields) |
| Calibration split | A JSON file whose `calibration.image_ids` lists the calibration patches, together with a label set of their clean labels |

The script below runs one round. It writes the next label set unless the stopping rule fires, and it records the selected formula, its calibration precision and every candidate's score.

```bash
python scripts/repair_round.py --round 2 --direction bg2c --pstar 0.3407 \
    --shards runs/affine/dynamics_r1 --labels-in runs/affine/labels_r1 \
    --labels-out runs/affine/labels_r2 --clean data/lizard/clean \
    --calibration data/lizard/calibration_split.json --proposer blind \
    --record runs/affine/round_2.json
```

The proposer can be `llm` (with `--llm-model` pointing at Qwen3-32B), `blind`, `library`, or a pattern such as `results/llm_proposals/lizard_affine_r{round}.json` that replays the proposals recorded in our runs. To reproduce the paper's round 1 exactly, pass `--rank-precision float32`, because the five rank-combination signals of that round were computed in float32 and those of every later round in float64. The two settings differ only in the last float32 bit, and both give the same values under NumPy 1 and NumPy 2.

We checked the package against the runs reported in the paper on 11 rounds, covering every noise variant, both edit directions, round 1 and both proposers. Starting from the checkpoint logs those runs stored, it reproduces the 13 signals, the 27 features, the pool statistics shown to the LLM, the calibration score of every candidate formula, the selected formula, all 799 edited label masks and the label Dice exactly. In Python, `annotation_repair.loop.run_chain` alternates training and repair until the stopping rule fires, and it takes the training step as a function until the nnU-Net setup is released. The unit tests run on small synthetic data with `pytest -q`.

| Module | Paper |
|---|---|
| `signals.py`, `features.py` | Section 2.1 and Table 3, the candidate pool and its 27 features |
| `formula.py`, `proposers.py` | Section 2.2 and Appendix B, the formula grammar, the LLM prompt, blind search and the rule library |
| `selection.py` | Section 2.2, calibrated formula selection |
| `editing.py`, `stopping.py` | Section 2.3, the edit step, the break-even precision and the stopping rule |
| `metrics.py` | Section 3.3, label Dice and edit precision |
| `calibration.py` | Appendix A, the calibration split |

## Repository layout

```
annotation_repair/             the repair loop (see the module table above)
configs/lizard_variants.yaml   edit direction, break-even precision p* and stopping round per noise variant
data_prep/
  lizard_patches.csv           every patch with its split, source image, crop position and calibration flag
  noise/                       the six noise generators and run_all_noise.sh
results/
  chains.json                  every round of the LLM, blind-search and random-pixel chains
  baselines.json               model Dice of the published methods and the two references
  replay/<variant>_r<k>.json   every candidate formula of every proposer, with both precisions
  llm_proposals/               the LLM's 24 proposals per noise variant and round, with hypotheses
scripts/
  repair_round.py              runs one correction round
  make_tables.py               rebuilds the tables from results/
  make_figures.py              rebuilds the rounds figure from results/
tests/                         unit tests on synthetic data
```

## Results files

All values are stored as fractions between 0 and 1, and the paper prints 100 times the value. Every run uses seed 42 and the epoch-100 checkpoint, trained on NVIDIA L40S GPUs (the fold models of confident learning ran on A100 GPUs).

| Quantity | Definition |
|---|---|
| Dice | Following CASC-AI, the mean of background and foreground Dice, computed from pixel counts pooled over all images |
| Model Dice | Dice of a retrained nnU-Net on the clean test set (401 patches) |
| Label Dice | Dice of the training labels against the clean labels on the 641 training patches outside the calibration split |
| Edit precision | Share of edits that give exactly the clean label, on the same 641 patches, either for one round or cumulative up to that round |
| Calibration precision | Precision of a formula's top 10% among the candidates on the 158 calibration patches, which is how formulas are selected |

In `chains.json`, round 0 holds the noisy labels and the model trained on them, and the model listed for round k is the one trained on the labels after round k. The random-pixel chain edits as many pixels as the LLM chain in every round, drawn at random from the same candidate pool. The replay files keep, for each round of the LLM chain, the candidate pool's size and every candidate formula from the LLM, the 54-rule library and eleven blind-search draws, each with its calibration precision and its edit precision on the non-calibration patches (`app_precision`).

The LLM is Qwen3-32B with greedy decoding and thinking mode enabled, served with vLLM. Greedy decoding is not guaranteed to give the same output on other GPUs or vLLM versions, so `results/llm_proposals/` is the exact record of what the model proposed in our runs, and the replay files let you rerun formula selection without an LLM.

## Data

This repository does not contain any images or labels. Instead, it provides what is needed to rebuild every dataset in the paper from [Lizard](https://warwick.ac.uk/fac/cross_fac/tia/data) (Graham et al., ICCV Workshops 2021), which should be downloaded from its official page under its own license.

Data preparation runs in two steps. The first cuts the official images into 512 by 512 patches, split into 799 training, 132 validation and 401 test patches with no source image shared across splits, and `data_prep/lizard_patches.csv` lists every patch with its split, source image, crop position and calibration flag. The second applies the six noise generators in `data_prep/noise/` with fixed seeds to the training and validation labels, which gives the noise variants shrinkage, missing, affine, expansion, edge noise and adding, while the test labels stay clean. Their code is identical to the code that produced the paper's noisy labels, and `data_prep/README.md` describes each one and its parameters.

## Coming next

- The nnU-Net training setup with the checkpoint logging the loop reads
- The baselines (GCE, NCE+NMAE, NR-Dice, soft bootstrapping, CASC-AI, SELFIE-style relabeling, confident learning, ADELE and relabeling to the prediction)
- The script that cuts the patches from the official Lizard download, and the one that turns the annotations into the label masks the loop reads

## Citation

The citation will be added once the paper is published.

## License

A license will be added before the code release. Data generated from Lizard with these scripts remains under the Lizard license.

## Acknowledgements

This work builds on the [Lizard](https://warwick.ac.uk/fac/cross_fac/tia/data) dataset, [nnU-Net](https://github.com/MIC-DKFZ/nnUNet), [CASC-AI](https://github.com/ddrrnn123/CASC-AI) and its benchmark noise generators, [Qwen3](https://github.com/QwenLM/Qwen3) and [vLLM](https://github.com/vllm-project/vllm).
