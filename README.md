# FaceGuard: CNN Face Recognition + Adversarial ML Red Team / Blue Team

A two-part project: first building `FaceGuardCNN`, a lightweight convolutional face-recognition model, then attacking and defending it.

## Part 1 — FaceGuard CNN (`01_faceguard_cnn_face_recognition.ipynb`)

A CNN for 40-class face identification on the Olivetti faces dataset (64x64 grayscale), using four conv blocks (Conv → BatchNorm → ReLU → MaxPool), global average pooling, dropout, and a single fully-connected output layer.

- **Test accuracy: 98.75%**
- Replacing the typical `Flatten` + large dense layer with **global average pooling** cuts the classifier head from ~7.3M parameters (a common baseline approach) down to **~10K parameters** — a >99% reduction — while matching or beating its accuracy and reducing overfitting risk.
- Includes a simple access-control function built on top of the trained classifier.

## Part 2 — Model Stealing & Adversarial Attacks (`02_model_stealing_and_adversarial_attacks.ipynb`)

A red-team/blue-team exercise treating the trained model as a black box:

- **Model stealing:** a substitute model is trained using only hard-label query access to the victim (`faceguard_victim.pt`, included in this repo).
- **Adversarial attacks:** targeted PGD perturbations are crafted against the substitute model.
- **Transferability:** tests whether adversarial examples crafted on the substitute transfer to fool the original victim model.
- **Defence:** an adversarial-training procedure is evaluated as a blue-team countermeasure.

## Data

This uses the [Olivetti faces dataset](https://scikit-learn.org/stable/datasets/real_world.html#the-olivetti-faces-dataset) (available via `sklearn.datasets.fetch_olivetti_faces`), augmented to a larger set of grayscale `(64, 64)` images. The augmentation script that produced the original `augmented_faces.npy` isn't part of this repo, so to rerun Part 1/2 end-to-end you'll need to regenerate an augmented set (standard augmentations — small rotations, flips, noise — work fine) and place it at `Augmented Olivetti/augmented_faces.npy` + `augmented_labels.npy` alongside the notebooks.

The trained victim weights (`faceguard_victim.pt`) **are** included, so Part 2 can be run directly without retraining Part 1.

## Tech stack

PyTorch, NumPy, scikit-learn, Matplotlib.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook 01_faceguard_cnn_face_recognition.ipynb
```
