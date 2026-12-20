
from pathlib import Path
from PIL import Image

raw = Path("fingerprint_image.raw").read_bytes()

# Unpack two 4-bit pixels from each byte
pixels = []
for byte in raw:
    pixels.append((byte >> 4) * 17)
    pixels.append((byte & 0x0F) * 17)

img = Image.new("L", (256, 288))
img.putdata(pixels)
img.save("fingerprint_corrected.png")

print("Corrected image saved: 256 x 288")
