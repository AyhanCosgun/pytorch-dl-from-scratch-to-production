import torch
import matplotlib.pyplot as plt


def add_label_noise(y_train, noise_rate=0.2):
    """
    Adds label noise to the training labels
    in oreder to simulate an overfitting scenario."""

    y_noisy = y_train.clone()

    n_samples = len(y_noisy)
    n_noisy = int(n_samples * noise_rate)

    indices = torch.randperm(n_samples)[:n_noisy]

    # Exchange of labels: 0 -> 1, 1 -> 0
    y_noisy[indices] = 1 - y_noisy[indices]

    return y_noisy


torch.manual_seed(42)
n = 1000
class_0 = torch.randn(n, 2) + torch.tensor([-2.0, 0.0])
class_1 = torch.randn(n, 2) + torch.tensor([2.0, 0.0])
# class_0_center = class_0.mean(dim=0)
# class_1_center = class_1.mean(dim=0)
# print(f"Class 0 center: {class_0_center}")
# print(f"Class 1 center: {class_1_center}")

class_0_with_labels = torch.cat((class_0, torch.zeros(n, 1)), dim=1)
class_1_with_labels = torch.cat((class_1, torch.ones(n, 1)), dim=1)
dataset = torch.cat((class_0_with_labels, class_1_with_labels), dim=0)
print(f"Dataset shape: {dataset.shape}")

dataset_noisy = dataset.clone()
dataset_noisy[n:, 2] = add_label_noise(dataset_noisy[n:, 2], noise_rate=0.2)
print(f"Dataset with label noise shape: {dataset_noisy.shape}")
dataset_class_0_center = dataset_noisy[dataset_noisy[:, 2] == 0][:, :2].mean(dim=0)
dataset_class_1_center = dataset_noisy[dataset_noisy[:, 2] == 1][:, :2].mean(dim=0)
print(f"Dataset Class 0 center: {dataset_class_0_center}")
print(f"Dataset Class 1 center: {dataset_class_1_center}")

colors = ['blue' if label == 0 else 'red' for label in dataset_noisy[:, 2]]
labels = ['Class 0' if label == 0 else 'Class 1' for label in dataset_noisy[:, 2]]


plt.figure(figsize=(10, 6))
plt.scatter(dataset_noisy[:, 0], dataset_noisy[:, 1],
            c=colors,
            alpha=0.5,
            label=labels)
plt.scatter(dataset_class_0_center[0], dataset_class_0_center[1], color='black', marker='x',
            s=100, label='Class 0 Center')
plt.scatter(dataset_class_1_center[0], dataset_class_1_center[1], color='black', marker='x',
            s=100, label='Class 1 Center')
plt.title('Gaussian Blobs')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.legend()
plt.savefig("gaussian_blob_seed_42.png", dpi=200, bbox_inches="tight")
