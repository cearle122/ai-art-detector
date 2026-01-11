import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path
from tensorflow.keras.models import load_model

model = load_model('models/ai_detector.h5')
print("Model loaded")

test_dir = Path('data/split/test')

test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224,224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

print(f"\nFound {test_generator.samples} test images")
print(f"Classes: {test_generator.class_indices}")

test_loss, test_accuracy = model.evaluate(test_generator)
print(f"\nTest Results:")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")