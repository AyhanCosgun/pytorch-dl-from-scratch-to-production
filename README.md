# PyTorch: From Scratch to Production

A progressive collection of practical deep learning exercises, moving from tensor operations and automatic differentiation to neural networks, vision, sequence models, and deployment concepts. The final production scripts are intentionally empty placeholders for future implementation.

## Modules

- `01_tensors_autograd/`: tensor creation, operations, gradient tracking, manual backpropagation, and a neuron.
- `02_mlp_networks/`: multilayer perceptrons, activation functions, training steps, synthetic data, and data loading.
- `03_computer_vision/`: image loading, convolution, CNNs, evaluation, and transfer learning. No pretrained `.pth` weights are included.
- `04_sequences_transformers/`: tokenization, embeddings, sequence models, attention, and pretrained NLP pipelines.
- `05_production_ship_it/`: checkpointing, fine-tuning, prediction, and profiling placeholders, plus an installable `dl_predictor` package skeleton.

## Setup

Use Python 3.9 or newer and install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run an individual module script from its directory, for example `python first_tensor.py` or `python activations.py`. Vision and NLP exercises may download datasets or pretrained models when run.

## Visual examples

Activation functions:

![Activation function curves](images/activation_curves.png)

Synthetic Gaussian blobs:

![Gaussian blob dataset](images/gaussian_blob_seed_42.png)

Fashion-MNIST samples:

![Fashion-MNIST sample images](images/fashion_mnist_samples.png)
