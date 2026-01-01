import json
from tensorflow import keras

# Load patched model config
with open("model_config.json", "r") as f:
    model_config = json.load(f)

# Fix any shape strings that are still strings
def fix_shapes(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            # Convert string representations of lists to actual list
            if k in ["batch_input_shape", "shape", "target_shape"] and isinstance(v, str):
                # Example: "[None,224,224,3]" -> [None,224,224,3]
                obj[k] = [None if x=="None" else int(x) for x in v.strip("[]").split(",")]
            else:
                fix_shapes(v)
    elif isinstance(obj, list):
        for item in obj:
            fix_shapes(item)

fix_shapes(model_config)

# Rebuild model from patched config
try:
    model = keras.models.model_from_config(model_config)
    print("✅ Model rebuilt successfully from config.")
except Exception as e:
    print("❗ Error rebuilding model from config:", e)

# Optionally save a compatible .keras model
model.save("hurricane_damage_classifier_compatible.keras")
print("✅ Saved compatible .keras model.")
