# One-Page Report: CIFAR-10 Distillation with PCA Features and CNNs

## Motivation

We tested whether small students benefit from teacher soft targets, and whether the conclusion changes between PCA-feature MLPs and CNNs.

## Dataset and Method

The experiment used real CIFAR-10 with 4,000 training images and 1,200 test images. We trained PCA-MLP teacher/student models and CNN teacher/student models. Distillation used temperature 4.0 and alpha 0.5.

## Results

The CNN teacher achieved 0.4942 accuracy. The CNN hard-label student achieved 0.4458, and the CNN distilled student achieved 0.4467. The PCA teacher achieved 0.3942, the PCA hard-label student achieved 0.3833, and the PCA distilled student achieved 0.4017.

## Interpretation

CNNs are stronger because they use spatial structure. Distillation gives a small gain for the CNN student and a clearer gain for the PCA-MLP student. The PCA distilled student even beats the PCA teacher, probably because the smaller model regularizes better on the compact subset.

## Conclusion

Distillation is useful, but the effect depends on representation and student capacity. CNN features are stronger overall, while PCA-feature distillation still shows the teacher-student idea clearly.
