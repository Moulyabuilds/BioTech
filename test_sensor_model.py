
import numpy as np
import onnxruntime as ort
from PIL import Image

model = ort.InferenceSession(
    "models/biotech_resnet50.onnx",
    providers=["CPUExecutionProvider"]
)

image = Image.open("fingerprint_corrected.png").convert("RGB")
image = image.resize((224, 224))

arr = np.array(image, dtype=np.float32)

# ResNet50 preprocessing: RGB to BGR and mean subtraction
arr = arr[..., ::-1].copy()
arr[..., 0] -= 103.939
arr[..., 1] -= 116.779
arr[..., 2] -= 123.680

arr = np.expand_dims(arr, axis=0)

output = model.run(None, {
    model.get_inputs()[0].name: arr
})[0][0]

classes = ["A+", "A-", "AB+", "AB-", "B+", "B-", "O+", "O-"]

for i in np.argsort(output)[::-1][:3]:
    print(classes[i], round(float(output[i]) * 100, 2), "%")
