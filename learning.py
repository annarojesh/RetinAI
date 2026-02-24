import matplotlib.pyplot as plt

epochs = list(range(1, 21))
train_accuracy = [
    0.6935, 0.7659, 0.7922, 0.7952, 0.8304,
    0.8389, 0.8604, 0.8809, 0.8928, 0.8983,
    0.9041, 0.9123, 0.9010, 0.8990, 0.8962,
    0.8768, 0.8840, 0.8655, 0.8696, 0.8553
]
val_accuracy = [
    0.7322, 0.7787, 0.7541, 0.7896, 0.8497,
    0.8197, 0.8388, 0.8388, 0.8415, 0.8552,
    0.8552, 0.8525, 0.8470, 0.8306, 0.8443,
    0.8497, 0.8443, 0.8115, 0.8115, 0.8197
]

plt.figure(figsize=(10, 6))
plt.plot(epochs, train_accuracy, label='Train Accuracy', marker='o')
plt.plot(epochs, val_accuracy, label='Validation Accuracy', marker='s')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy over Epochs')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("train_val_accuracy_graph.png")
plt.show()