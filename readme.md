## Pretrained weights

Use the diffusion weights from [DiffPure](https://github.com/NVlabs/DiffPure). Place `checkpoint_8.pth` for CIFAR-10 and `256x256_diffusion_uncond.pt` for ImageNet in `./pretrained/guided_diffusion/`.

Select the CIFAR-10 classifier with `--classifier`.

- `wrn-28-10` (default) downloads the RobustBench Standard weights automatically to `./models/cifar10/L2/Standard.pt`.
- `wrn-70-16` requires a manual download. Follow the [DiffPure](https://github.com/NVlabs/DiffPure) instructions and save the checkpoint to `./models/cifar10/Linf/weights-best.pt` or specify its path with `--wrn70_ckpt`.

## Datasets

Torchvision automatically downloads CIFAR-10 and SVHN to `./dataset/{}`, where `{}` is the dataset name. Download ImageNet manually and set `imagenet_path` in `path.py` to its parent directory (so that `<imagenet_path>/imagenet` contains the torchvision ImageNet files). The evaluation uses torchvision's ImageNet loader without LMDB.

## Running experiments

Install the dependencies from the repository root.

```bash
pip install -r requirements.txt
```

Each script launches four processes on GPUs 0–3. Run the command for the evaluation you want.

| Command | Dataset | Attack | Default epsilon |
| --- | --- | --- | --- |
| `sh scripts/cifar10.sh` | CIFAR-10 | PGD L∞ | 8/255 |
| `sh scripts/cifar10_l2.sh` | CIFAR-10 | PGD L2 | 0.5 |
| `sh scripts/bpda.sh` | CIFAR-10 | BPDA L∞ | 8/255 |
| `sh scripts/imagenet.sh` | ImageNet | PGD L∞ | 4/255 |

To customize an evaluation, edit the flags passed to `ddp_test.py` in the script.

- `--psp_mode project` (default) limits the shortest angular difference between low-frequency phases and the reference to `--delta` radians. `--psp_mode replace` copies the reference phases at those frequencies.
- `--attack_method` accepts `pgd` (default), `bpda`, or `aa` (AutoAttack) for L∞. CIFAR-10 and ImageNet also support `pgd_l2` and `aa_l2` for L2.
- `--eps` overrides the perturbation budget. L∞ defaults to 8/255 for CIFAR-10 and SVHN and 4/255 for ImageNet. L2 defaults to 0.5 for CIFAR-10 and 3.0 for ImageNet.

### Visualization

Evaluation saves original images in `./original`, adversarial images in `./adv`, and purified images in `./pure_images`. Filenames include the distributed rank.
