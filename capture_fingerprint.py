
import serial
import time

ser = serial.Serial("COM3", 115200, timeout=0.5)
time.sleep(2)

print("Waiting for ESP32...")

while True:
    line = ser.readline()
    if b"READY" in line:
        break
    if b"ERROR" in line:
        ser.close()
        raise RuntimeError("Fingerprint sensor connection failed")

print("Place your finger on the sensor now...")

data = bytearray()
last_data = time.time()
started = False
deadline = time.time() + 120

while time.time() < deadline:
    chunk = ser.read(4096)

    if chunk:
        data.extend(chunk)
        last_data = time.time()
        started = True
    elif started and time.time() - last_data > 10:
        break

ser.close()

with open("fingerprint_packets.bin", "wb") as f:
    f.write(data)

print("Bytes received:", len(data))
print("Saved as fingerprint_packets.bin")
