# Digit Recognizer (simple)

A small neural network that learns to read handwritten digits (0–9). It gets **97.2%** of unseen test images right (350 of 360).

Built with scikit-learn's `MLPClassifier` on the built-in `load_digits` dataset: 1,797 images of 8×8 pixels.

## How it works

1. **Load data:** 1,797 digit images, each flattened to 64 pixel values, scaled to 0–1.
2. **Split:** 80% for training (1,437 images), 20% held back for testing (360 images).
3. **Train:** a neural network with one hidden layer of 32 neurons (64 → 32 → 10).
4. **Evaluate:** accuracy on the test set.
5. **Visualise:** loss curve, confusion matrix and sample predictions.

## Results

| Training loss | Confusion matrix | Sample predictions |
| --- | --- | --- |
| ![Loss curve](1_loss_curve.png) | ![Confusion matrix](2_confusion_matrix.png) | ![Sample predictions](3_sample_predictions.png) |

- Test accuracy: 97.2%
- Training accuracy: 99.9%
- Training stopped on its own after 457 of 500 allowed epochs.

## Run it

```bash
pip install -r requirements.txt
python3 digit_recognizer_simple.py
```

The script prints the accuracy and saves the three pictures in the current folder.

## Study material

- [`Digit Recognizer Study Guide.pdf`](<Digit Recognizer Study Guide.pdf>): key concepts, a line-by-line code walkthrough, how to read the results, experiments to try, and a 15-question quiz.
- [`Digit Recognizer Flashcards.pdf`](<Digit Recognizer Flashcards.pdf>): 40 printable flashcards. Print double-sided, flip on the long edge, and cut along the dashed lines.
