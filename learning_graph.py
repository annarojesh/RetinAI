import matplotlib.pyplot as plt

# Example dummy values – replace with your actual data
epochs = list(range(1, 21))
train_acc = [0.69, 0.76, 0.79, 0.79, 0.83, 0.81, 0.83, 0.84, 0.84, 0.90, 0.91, 0.92, 0.90, 0.90, 0.89, 0.87, 0.88, 0.86, 0.87, 0.86]
val_acc   = [0.73, 0.78, 0.76, 0.79, 0.85, 0.82, 0.84, 0.84, 0.84, 0.86, 0.86, 0.85, 0.84, 0.83, 0.85, 0.84, 0.81, 0.81, 0.82, 0.83]

train_loss = [1.2 - 0.03*i for i in range(20)]  # dummy decreasing loss
val_loss = [1.0 - 0.02*i for i in range(20)]

# Plotting
plt.figure(figsize=(12, 6))

# Accuracy Plot
plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, 'o-', label='Train Accuracy')
plt.plot(epochs, val_acc, 's-', label='Validation Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Loss Plot
plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, 'o-', label='Train Loss')
plt.plot(epochs, val_loss, 's-', label='Validation Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("learning_curve.png")
plt.show()