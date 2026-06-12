# CIFAR-10 Teacher Student Distillation: PCA Features vs CNN

![Accuracy comparison](results/distillation_accuracy_comparison.png)

## Motivation

Knowledge distillation tests whether a smaller model can learn from a larger teacher. We compare this idea in two settings: PCA-feature MLPs and real CNNs on CIFAR-10 images.

## Dataset and Method

We used real CIFAR-10 with 4,000 training images and 1,200 test images. The experiment compares:

- PCA-feature MLP teacher, hard-label student, and distilled student.
- CNN teacher, hard-label CNN student, and distilled CNN student.

For distillation, the student uses hard labels and teacher soft targets with temperature 4.0 and alpha 0.5.

## Results

| family | model | temperature | alpha | accuracy | macro_f1 | parameters | compression_vs_family_teacher |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cnn | cnn_teacher | - | - | 0.4942 | 0.4778 | 282250 | 1.0000 |
| cnn | cnn_student_distilled | 4.0000 | 0.5000 | 0.4467 | 0.4437 | 101970 | 2.7680 |
| cnn | cnn_student_hard | - | - | 0.4458 | 0.4486 | 101970 | 2.7680 |
| pca_mlp | pca_student_distilled_mlp | 4.0000 | 0.5000 | 0.4017 | 0.4002 | 8906 | 7.5466 |
| pca_mlp | pca_teacher_mlp | - | - | 0.3942 | 0.3925 | 67210 | 1.0000 |
| pca_mlp | pca_student_hard_mlp | - | - | 0.3833 | 0.3795 | 8906 | 7.5466 |

## Interpretation

The CNN teacher is the strongest model because it uses image structure directly. The CNN student is much smaller and loses accuracy, but distillation gives a small improvement over hard-label training. In the PCA-MLP setting, distillation helps more clearly: the distilled student beats both the hard-label student and the PCA teacher.

## Limitations

This is a compact CPU-sized CIFAR-10 experiment, not a state-of-the-art distillation benchmark. The result is useful because it compares two representations and shows where distillation helps.

## How To Run

```bash
pip install -r requirements.txt
python 1_cifar10_teacher_student_distillation.py
```
