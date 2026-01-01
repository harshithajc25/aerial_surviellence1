import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -------------------
# PATHS
# -------------------
MODEL_PATH = "hurricane_damage_classifier.h5"
TEST_DIR = r"C:\Users\harsh\Downloads\hurricane\test"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# -------------------
# Load model
# -------------------
model = load_model(MODEL_PATH)

# -------------------
# Load test data
# -------------------
test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# -------------------
# Predictions
# -------------------
y_true = test_gen.classes
y_pred_prob = model.predict(test_gen).ravel()
y_pred = (y_pred_prob > 0.5).astype(int)

# -------------------
# Metrics
# -------------------
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

print("📊 Model Performance")
print(f"Accuracy : {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall   : {recall:.2f}")
print(f"F1 Score : {f1:.2f}")

# -------------------
# Confusion Matrix
# -------------------
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=["No Damage", "Damage"],
            yticklabels=["No Damage", "Damage"],
            cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix – Hurricane Damage")
plt.show()

# -------------------
# Classification Report
# -------------------
print("\nDetailed Classification Report")
print(classification_report(y_true, y_pred, target_names=["No Damage", "Damage"]))
