import tensorflow as tf
from tensorflow.keras import datasets,layers,models
import matplotlib.pyplot as plt
import os

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("graphs", exist_ok=True)

#Load MNIST dataset
(train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()

#Normalize data
train_images = train_images / 255.0
test_images = test_images / 255.0

#Reshape for CNN
train_images = train_images.reshape((-1,28,28,1))
test_images = test_images.reshape((-1,28,28,1))

#Build CNN model
model=models.Sequential([
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    
    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D((2,2)),
    
    layers.Flatten(),
    
    layers.Dense(64,activation='relu'),
    layers.Dense(10,activation='softmax')
])

#compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
#Train
history=model.fit(
    train_images,
    train_labels,
    epochs=5,
    validation_data=(test_images,test_labels)
)
#Evaluate
test_loss,test_acc=model.evaluate(test_images,test_labels)

print(f"\nTest accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

#Save model
model.save("models/mnist_cnn_model.h5")

#Accuracy Graph
plt.figure(figsize=(8,5))
plt.plot(history.history['accuracy'],label='Train Accuracy')
plt.plot(history.history['val_accuracy'],label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig("graphs/accuracy.png")
plt.close()

#Loss Graph
plt.figure(figsize=(8,5))
plt.plot(history.history['loss'],label='Train Loss')
plt.plot(history.history['val_loss'],label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig("graphs/loss_graph.png")
plt.close()

print("\nGraphs saved in graphs folder.")
print("Model saved in models folder.")
