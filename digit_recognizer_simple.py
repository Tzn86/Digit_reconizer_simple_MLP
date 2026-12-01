from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Step 1: Load data
digits = load_digits()
X = digits.data / 16          # pictures (scaled to 0–1)
y = digits.target             # correct answers

# Step 2–3: Split (hide 20% for the test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Create and train the neural network
model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=42)
model.fit(X_train, y_train)

# Step 5: Evaluate
accuracy = model.score(X_test, y_test)
print("Test accuracy:", round(accuracy * 100, 1), "%")

# Step 6: Predict one image
prediction = model.predict([X_test[0]])
print("Prediction:", prediction[0], "Real answer:", y_test[0])


# ---------- Pictures ----------

# Picture 1: Loss curve (how the loss went down during training)
plt.figure(figsize=(6, 4))
plt.plot(model.loss_curve_)
plt.title("Training loss (lower is better)")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.tight_layout()
plt.savefig("1_loss_curve.png")
plt.close()

# Picture 2: Confusion matrix (which digits get mixed up)
ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, cmap="Blues")
plt.title("Confusion matrix (test set)")
plt.tight_layout()
plt.savefig("2_confusion_matrix.png")
plt.close()

# Picture 3: Some test images with the model's guesses
predictions = model.predict(X_test)

fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_test[i].reshape(8, 8), cmap="gray_r")
    if predictions[i] == y_test[i]:
        color = "green"
    else:
        color = "red"
    ax.set_title("guess " + str(predictions[i]) + " / real " + str(y_test[i]), color=color)
    ax.axis("off")
plt.tight_layout()
plt.savefig("3_sample_predictions.png")
plt.close()

print("Saved 3 pictures!")
