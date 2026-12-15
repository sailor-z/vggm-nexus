# VGGM-Nexus

VGGM-Nexus reconstructs a video or a set of images in 3D: camera poses, depth, point maps and 3D point tracks.

Project page: https://sailor-z.github.io/vggm-nexus/

## To do

- [x] Inference code and demos
- [x] Checkpoints
- [ ] Evaluation code
- [ ] Training code

## Installation

```bash
git clone https://github.com/sailor-z/vggm-nexus.git
cd vggm-nexus
conda create -n vggm-nexus python=3.12 -y
conda activate vggm-nexus
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Checkpoints

Both checkpoints are in [Sailorzc/vggm-nexus](https://huggingface.co/Sailorzc/vggm-nexus) on Hugging Face:

- `checkpoint-512-finetune.safetensors`: the fine-tuned checkpoint, which the demos download by default;
- `checkpoint-512-benchmark.safetensors`: the checkpoint used in the paper's experiments.

```bash
hf download Sailorzc/vggm-nexus checkpoint-512-finetune.safetensors --local-dir checkpoints
hf download Sailorzc/vggm-nexus checkpoint-512-benchmark.safetensors --local-dir checkpoints
```

## Demo

```bash
# 4D reconstruction (DAVIS examples)
python demo_4d.py --input examples/bike-packing --output outputs/bike-packing --viewer
python demo_4d.py --input examples/train --output outputs/train --viewer

# Multi-view reconstruction (ETH3D example)
python demo_multiview.py --input examples/facade --output outputs/facade --viewer

# The benchmark checkpoint
sed 's/source_fusion: source_sample/source_fusion: source_map_rcu/' configs/demo.yaml > benchmark.yaml
python demo_4d.py --input examples/bike-packing --output outputs/bike-packing_benchmark \
  --weights checkpoints/checkpoint-512-benchmark.safetensors --config benchmark.yaml
```

The viewer opens at http://localhost:8080. `--help` lists all options.

## BibTeX

```bibtex
@article{vggmnexus2026,
  title   = {VGGM-Nexus: Unified Visual Geometry-Grounded Model},
  author  = {Zhao, Chen and Sucar, Edgar and Lai, Zihang and Insafutdinov, Eldar and Lan, Yushi and Vedaldi, Andrea},
  journal = {arXiv preprint arXiv:2612.22103},
  year    = {2026}
}
```

## Licence

`vggm_nexus/backbone/aggregator.py`, `vggm_nexus/backbone/layers.py`, `vggm_nexus/backbone/vision_transformer.py`,
`vggm_nexus/pyramid.py` and `vggm_nexus/camera.py` adapt code from VGGT-Omega (FAIR Noncommercial Research License,
see [third_party_licenses/LICENSE-VGGT-Omega](third_party_licenses/LICENSE-VGGT-Omega)); `layers.py` and
`vision_transformer.py` also carry DINOv3 code (DINOv3 License Agreement). The example images come from
[DAVIS](https://davischallenge.org) and [ETH3D](https://www.eth3d.net).
