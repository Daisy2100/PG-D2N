# PG-D2N: Darkening and Light-Source Decomposition for Low-Resource Day-to-Night Synthesis

**Tz-Han Lin, Yi-Chung Chen** · National Chung Hsing University, Taiwan

[CV4DC 2026 @ ACCV 2026](https://cv4dc.github.io/2026/accepted-papers/) · Oral Session 2 · Poster 51 · Non-Proceedings Track

Official implementation of PG-D2N. Turn daytime road images into nighttime training images while keeping the original bounding-box coordinates. The three pretrained experts and a small set of optical templates are included.

## Quick start

Use Python 3.10 in a fresh environment. From the cloned repository, install the dependencies, then supply your own daytime photo as `day.jpg`.

```bash
python -m pip install -r requirements.txt
python generate.py --input day.jpg --scene city --output night.jpg
```

No training, annotations or separate checkpoint download is required. The script uses CUDA when available and otherwise runs on CPU. Use PNG for lossless output.

To process a folder on CPU, run the following command. Each supported file in the top level of `day/` produces a PNG with the same stem in `night/`.

```bash
python generate.py --input day --scene highway --output night --device cpu --seed 42
```

Supported image types are JPEG, PNG and BMP. Use unique file stems. The output retains the input dimensions. The CLI pads unsupported sizes at the right and bottom for the two pooling stages, then crops the output back to the original size.

## Scene selection

Choose the scene with `--scene`. There is no automatic routing. For a mixed folder, group the images by scene and run one command per group.

| Scene in the paper | `--scene` | Default g | Darkening weights | Light-source weights |
| --- | --- | ---: | --- | --- |
| City Street | `city` | 3 | [dark.pth](weights/city/dark.pth) | [halo.pth](weights/city/halo.pth) |
| Open Corridor (BDD100K Highway) | `highway` | 2 | [dark.pth](weights/highway/dark.pth) | [halo.pth](weights/highway/halo.pth) |
| Residential | `residential` | 1 | [dark.pth](weights/residential/dark.pth) | [halo.pth](weights/residential/halo.pth) |

## Method

Each expert has **177,826 trainable parameters** (about 0.7 MB in FP32). Two CNNs process the same RGB image.

- [DegradationCNN](pg_d2n/dark_model.py) (28,929 parameters, originally named `LightDegradationCNN`) predicts a pixel-wise darkening map.
- [HaloCNN](pg_d2n/halo_model.py) (148,897 parameters) predicts a light-source map.

The [darkening renderer](inference/PGD2NDegradationInference.py) applies spatial gamma correction to the HSV value channel, $v_{\mathrm{dark}} = k_{\mathrm{total}}\,v^{\gamma}$, with a small numerical offset in the implementation. The [light renderer](inference/PGD2NHaloInference.py) compensates brightness near light sources, adds glow, scattering and reflections, and combines the layers by screen blending. Neither stage warps the scene.

## Retraining

Generation needs only an RGB image. To retrain the two CNNs, obtain BDD100K daytime images, single-channel semantic segmentation train-ID masks and image attributes. BDD100K images and annotations are excluded from this repository.

1. Put the images under `data/bdd/images/`. Put the train-ID masks in `data/bdd/masks/train/` and `data/bdd/masks/val/`. Pair `<id>.jpg` with `<id>_train_id.png`. Use class IDs, not color previews.
2. Use the BDD100K image-level JSON lists as `data/bdd/train.json` and `data/bdd/val.json`. Each entry needs `name`, `attributes.timeofday` and `attributes.scene`. Selection keeps daytime frames with a matching mask and at most 1,000 images per scene, in input order.
3. Prepare the data and train the two branches separately. These commands train City Street. Use `--scene_mode 3` for Highway or `--scene_mode 4` for Residential.

```bash
python scripts/select_daytime.py --images data/bdd/images --masks data/bdd/masks --metadata data/bdd/train.json data/bdd/val.json
python scripts/prepare_bucket_a.py
python scripts/train_pg_d2n_degradation.py --scene_mode 2
python scripts/train_pg_d2n_halo.py --scene_mode 2
```

The original preprocessing resizes image/mask pairs to 256 × 144 (width × height). Both training loaders then use 256 × 128 (height × width). [The dataset mapping](pg_d2n/dataset.py) converts train IDs to binary masks. The darkening loss uses these masks and image brightness. The light-source loss uses red and amber pixel cues for candidate emitters and semantic masks to suppress responses elsewhere.

Both trainers use Adam (learning rate 0.0001, weight decay 0.00001), batch size 8 and at most 40 epochs. **Early stopping monitors mean training loss.** The original scripts save a checkpoint when that loss drops by more than 0.0001 and stop after five consecutive epochs without such an improvement. The two metadata files supply candidate frames for training. There is no separate validation-loss loop.

Checkpoints and loss logs go to `model/`. To try a retrained pair, set its paths in the corresponding preset. The included weights stay untouched.

## Configuration

[pg_d2n/config.py](pg_d2n/config.py) contains the scene presets and the original parameter values.

- `PRESETS` selects two repository-relative checkpoint paths and the default level **g**. Override it with `--g 1`, `--g 2`, `--g 3` or `--g 4`. The CNNs stay fixed. The renderer changes the attenuation range, gamma mapping and optical strength. Some optical effects saturate at level 3.
- `SCENE_CONFIGS` contains the renderer parameters **ψ** under `dark` and `halo`. These control exposure, attenuation, gamma, saturation, light compensation and glow. The `theta_*` ranges and `w_*` weights are used for training.
- Rendering samples attenuation, flare intensity and templates. Use `--seed` for repeatable runs with the same environment, device, template pool and input order. For a folder, the seed advances by one per image in filename order.

### Optical templates

The quick start uses **8 scattering and 8 reflective templates** from [Flare7K](https://github.com/ykdai/Flare7K). These unmodified templates are distributed for non-commercial use under the [S-Lab License 1.0](assets/Flare7K/LICENSE). Credit goes to Yuekun Dai, Chongyi Li, Shangchen Zhou, Ruicheng Feng and Chen Change Loy, *Flare7K: A Phenomenological Nighttime Flare Removal Dataset* (NeurIPS 2022).

The paper used 5,000 scattering and 2,000 reflective templates. A smaller pool can change the sampled effects even with the same seed. To use the full pool, download Flare7K from the authors and point `--flare-root` at the folder containing `Scattering_Flare/Compound_Flare/` and `Reflective_Flare/`.

```bash
python generate.py --input day.jpg --scene residential --output night.png --flare-root data/Flare7K --seed 42
```

## Citation

```bibtex
@misc{lin2026pgd2n,
  author       = {Tz-Han Lin and Yi-Chung Chen},
  title        = {{PG-D2N}: Darkening and Light-Source Decomposition for Low-Resource Day-to-Night Synthesis},
  year         = {2026},
  howpublished = {3rd Workshop on Computer Vision for Developing Countries (CV4DC) at ACCV 2026},
  note         = {Non-Proceedings Track, Oral Session 2, Poster 51},
  url          = {https://cv4dc.github.io/2026/accepted-papers/}
}
```
