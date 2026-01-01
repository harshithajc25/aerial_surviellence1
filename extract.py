import h5py, json
from tensorflow import keras

print("🔍 Reading hurricane_damage_classifier.h5...")

# Open .h5 file directly (to patch config)
with h5py.File("hurricane_damage_classifier.h5", "r") as f:
    model_config_str = f.attrs["model_config"]
    if isinstance(model_config_str, bytes):
        model_config_str = model_config_str.decode("utf-8")
    model_config = json.loads(model_config_str)

print("✅ Model config loaded from .h5 file.")

# --- Fix incompatible fields ---
def patch_config(obj):
    if isinstance(obj, dict):
        # Fix dtype policy issues
        if "dtype" in obj and isinstance(obj["dtype"], dict):
            obj["dtype"] = obj["dtype"].get("name", "float32")
        # Rename 'batch_shape' → 'batch_input_shape'
        if "batch_shape" in obj:
            obj["batch_input_shape"] = obj.pop("batch_shape")
        # Recurse
        for k, v in obj.items():
            patch_config(v)
    elif isinstance(obj, list):
        for item in obj:
            patch_config(item)

patch_config(model_config)
print("🔧 Patched dtype + batch_shape successfully.")

# --- Save patched config ---
with open("model_config.json", "w") as f:
    json.dump(model_config, f, indent=2)

print("✅ model_config.json saved successfully.")
