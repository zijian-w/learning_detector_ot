# learning_detector_ot

Small demo repo for synthetic measurements, learning a simple detector operator, and demonstrates:
- Born inversion on a specified sample
- the CNN training/inference process

Note that we only include a small subset of dataset (30 samples) to keep this repo self-contained due to size limits. 
In the paper, we use a bigger (1000 samples) for training the neural network.
## Paper
- https://arxiv.org/pdf/2510.05341

## Pipeline

![IVML pipeline flow](./ivml_flow.png)

## Repo layout
- `data/`: small sample numpy inputs needed to run the demos
- `examples/`: runnable scripts (see below)
- `output/`: generated outputs (created automatically)
- `requirements.txt`: Python dependencies

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick demo (run from repo root)
```bash
# 1) generate measurements + learn a detector (writes into output/)
python examples/generate_measurements.py

# 2) Born inversion for the sig-idx-th sample
python examples/run_born_inversion.py --sig-idx 0 --lam 1e-5

# 3) train the CNN (use fewer epochs for a quick run)
python examples/run_training.py --device cpu --max-epochs 500

# 4) run CNN inference on the sig-idx-th sample
python examples/run_inference.py --sig-idx 0
```
