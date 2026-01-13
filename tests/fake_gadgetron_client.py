import socket
import numpy as np
import time
from gadgetron.messages import ConfigMessage, ImageMessage

HOST = 'localhost'
PORT = 18000
num_volumes = 5
shape = (64, 64, 32)

def main():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((HOST, PORT))
    print(f"Connected to AutoNeuro on {HOST}:{PORT}")
    
    # 1. Send the CONFIG message first (must be valid XML per Gadgetron spec)
    config_xml = '<gadgetronMessage><Version>1</Version><DummyConfig>True</DummyConfig></gadgetronMessage>'
    config_msg = ConfigMessage(config_xml)
    sock.sendall(config_msg.pack())
    print("Sent CONFIG message.")
    time.sleep(0.1)
    
    # 2. Send fake volume(s)
    for v in range(num_volumes):
        # Split into "images" (e.g., slices)
        volume = np.random.randn(*shape).astype(np.float32)
        for slice_idx in range(shape[2]):
            image2d = volume[:, :, slice_idx]
            # Gadgetron expects ISMRMRD ImageMessage objects for images
            img_msg = ImageMessage(image2d, image_type=1)  # image_type=1 (MAGNITUDE)
            sock.sendall(img_msg.pack())
            print(f"Sent slice {slice_idx} of volume {v+1}")
            time.sleep(0.01)
    sock.close()
    print("Done.")

if __name__ == "__main__":
    main()