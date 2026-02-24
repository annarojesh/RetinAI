import matplotlib.pyplot as plt

# Data extracted from the screenshot
epochs = list(range(1, 21))
train_acc = [0.6956, 0.7614, 0.7788, 0.7727, 0.8167, 0.8077, 0.8060, 0.8293, 0.8239, 0.8358, 
             0.8345, 0.8324, 0.8321, 0.8570, 0.8645, 0.8652, 0.8801, 0.8928]

val_acc = [0.7623, 0.8006, 0.8169, 0.8229, 0.7969, 0.8333, 0.8224, 0.8361, 0.8251, 0.8716, 
           0.8197, 0.8197, 0.8251, 0.8197, 0.8197, 0.8251, 0.8306, 0.8306]

# Plot the graph
plt.figure(figsize=(8,5))
plt.plot(epochs, train_acc, marker='o', linestyle='-', color='blue', label='Train Accuracy')
plt.plot(epochs, val_acc, marker='s', linestyle='--', color='red', label='Validation Accuracy')

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)

# Save the plot
plt.savefig("accuracy_plot.png")
plt.show()
