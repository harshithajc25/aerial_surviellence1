import tensorflow as tf

print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))

if tf.config.list_physical_devices('GPU'):
    print("\nGPU Details:")
    gpu_devices = tf.config.list_physical_devices('GPU')
    for i, gpu in enumerate(gpu_devices):
        print(f"GPU {i}:")
        print(f"  Name: {tf.config.experimental.get_device_details(gpu).get('device_name', 'Unknown')}")
        print(f"  Memory: {tf.config.experimental.get_memory_info('GPU:0')}")
else:
    print("\nNo GPU found. Training will use CPU (this will be slower).")
