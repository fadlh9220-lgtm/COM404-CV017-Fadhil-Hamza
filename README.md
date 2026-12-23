# CV-017 | Image-based waste sorting

Fadhil Hamza Sattar Mohammed Al-Aridhi — COM404

## Objective
Classify individual waste items into cardboard, glass, metal, paper, plastic and trash and compare a handcrafted vision pipeline with transfer learning. Both models use exactly the same stratified split (random seed 17).

## Source
The assigned Kaggle page is [Garbage classification](https://www.kaggle.com/datasets/asdasdasdasdas/garbage-classification). It did not resolve in the preparation environment, so the 2,527-image TrashNet archive was retrieved from the dataset authors, [Gary Thung and Mindy Yang](https://github.com/garythung/trashnet), via their [Hugging Face archive](https://huggingface.co/datasets/garythung/trashnet). Six class folders were validated. The archive is downloaded by fetch_data.py rather than re-distributed in the repository.

## Run
Use Python 3.11 or 3.12. CPU is sufficient; the first run downloads the ImageNet weights.

```bash
python -m pip install -r requirements.txt
python fetch_data.py
python classify.py
```

The data is split into 70% training, 15% validation and 15% test, approximately, with stratification. The smaller training classes receive rotation, horizontal flips and brightness augmentation to reach the median training class size. Neither validation nor testing receives augmentation.

### Handcrafted features
RGB images are resized to 128 × 128 and converted to HSV and grayscale. The three normalized 16-bin HSV histograms and 256-bin 8-neighbor LBP histogram form 304 features. StandardScaler is learned from training features, and a weighted RBF SVM selects C using validation macro F1.

### Transfer learning
MobileNetV2's ImageNet-pretrained trunk through block_14_add remains frozen. Its activations are cached to reduce compute; the upper layers and six-class softmax head train on those activations. First train the head with the pretrained tail frozen; then fine-tune the tail except batch-normalization layers using Adam with learning rate 0.0001. Early stopping monitors validation loss. The same held-out test set evaluates both models.

## Outputs
- results/metrics.json — both models' accuracy, macro F1, per-class F1, split counts and confusion matrices.
- results/confusion_matrices.png — matrices side by side (true labels on rows).
- results/per_class_f1.png and per_class_f1.csv — class-level comparisons.
- results/split.csv and predictions.csv — reproducible split and held-out predictions.
- results/training_history.json — training and validation learning history.
- report.pdf — two-page report.
- results/mobilenet_tail.weights.h5 — trained tail/head weights (frozen trunk weights are available from Keras).

## References
- Thung and Yang, [TrashNet](https://github.com/garythung/trashnet).
- [MobileNetV2, Keras Applications](https://keras.io/api/applications/mobilenet/).
- [Scikit-learn SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html).
- AI disclosure: ChatGPT assisted in writing code, running tests, documenting methods and generating the report. Review and understand the code and disclose AI assistance in the presentation.

No claim of industrial deployment or measured financial error cost is made.

## Quick live demo (after training or with bundled trained weights)
```bash
python predict.py examples/glass.jpg
```
The example images are copied from the held-out TrashNet test subset, with original filenames recorded in examples/sources.csv. The command returns one predicted label from each model. This quick demo does not retrain. TensorFlow may download the original ImageNet weights on first use.

Dataset archive SHA-256: `c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c`.

## Observed held-out performance

| Model | Accuracy | Macro F1 | Trash F1 |
|---|---:|---:|---:|
| HSV + LBP / SVM | 75.0% | 0.747 | 0.750 |
| Fine-tuned MobileNetV2 | 80.8% | 0.762 | 0.421 |

MobileNetV2 improves overall accuracy, but misroutes 12 of 20 trash images versus 5 of 20 for SVM. This could contaminate recycling streams.
