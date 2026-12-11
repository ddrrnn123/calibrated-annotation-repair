# Data preparation

This folder holds what is needed to rebuild the paper's datasets from the official [Lizard](https://warwick.ac.uk/fac/cross_fac/tia/data) download. It contains no images and no labels.

| File | Content |
|---|---|
| `lizard_patches.csv` | Every 512 by 512 patch, with its split, the image id the experiments use, its Lizard source image, the crop position (`y`, `x`) and whether it belongs to the calibration split |
| `noise/` | The six noise generators, their shared module and `run_all_noise.sh`, which applies all six with the paper's parameters |

The patch list fixes the split used in the paper, 799 training, 132 validation and 401 test patches with no source image shared across splits, and marks the 158 calibration patches (41 source images).

## Noise generators

The generators were written by Leiyue Zhao for the CASC-AI noise benchmark. Their code is identical to the code that produced the noisy labels in the paper, apart from file-writing details in `noise_common.py` and the input path, which is now a required argument. They read an instance-level COCO dataset and write a noisy copy of it, applying the noise to the training, validation and test labels (the paper uses only the noisy training and validation labels and always tests on clean labels).

| Noise variant | Command in `run_all_noise.sh` | What it does |
|---|---|---|
| Shrinkage | `noise_shrinkage.py --frac 0.5` | Reduces the linear size of every instance by 50% (about a quarter of its area) by keeping its innermost pixels, leaving instances of 16 pixels or fewer unchanged |
| Expansion | `noise_expansion.py --frac 0.5` | Increases the linear size of every instance by 50% (about 2.25 times its area) by growing it into the nearest background |
| Missing | `noise_missing.py` | Removes half of the instances in each image |
| Affine | `noise_affine.py` | Rotates half of the instances about their centroid by up to 30 degrees and shifts them by up to 10 pixels, without overlapping other instances |
| Adding | `noise_adding.py` | Adds up to half as many false-positive instances as an image has, taken from hematoxylin-rich blobs of 15 to 1,000 pixels (Otsu threshold on the H channel), nearest to existing instances first |
| Edge noise | `noise_edge.py` | Smooths the boundaries of half of the instances (morphological opening and closing, radius 2) and roughens the rest toward dark pixels within 3 pixels |

```bash
pip install -e ".[data]"          # numpy, scipy, pillow, opencv-python, scikit-image
bash data_prep/noise/run_all_noise.sh /path/to/Lizard
```

Every generator uses seed 0 and one random stream that runs through the images in file order. The noisy labels are therefore identical to the paper's only when the input dataset matches the one we used exactly, including the order of its images and annotations.

## Still to come

- A script that cuts the official Lizard images into the patches of `lizard_patches.csv` and writes the instance-level COCO dataset the generators read, with one image record per patch and cell class
- A script that turns the clean and noisy annotations into the label masks the repair loop reads (one class-index PNG per patch)
