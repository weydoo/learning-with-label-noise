# Image classification with noisy labels

**PyTorch · Convolutional neural networks · Team project**

When training labels are wrong, the chance of a mistake can depend on the true class. This project compares two ways of training a classifier under that kind of noise.

## Experiment

I compared generalised cross-entropy and forward loss correction across three datasets in **30 paired trials**. Within each pair, I matched the data split and random seed so differences in the training examples or initialisation would be less likely to distort the comparison.

| Approach | How it handles unreliable labels |
| --- | --- |
| Generalised cross-entropy | Limits how strongly examples with very low predicted probability for the assigned label influence learning. |
| Forward loss correction | Uses class transition probabilities to map the model's predictions to probabilities for the noisy labels before evaluating the loss. |

## Result on the three-class CIFAR subset

Generalised cross-entropy averaged **63.09% test accuracy over 10 runs**, outperforming forward loss correction by **8.58 percentage points**.

This comparison applies to the three-class subset. The other datasets need separate comparisons before drawing a broader conclusion about which loss to use.

---

[More projects by Vedang Goyal](https://github.com/weydoo)
