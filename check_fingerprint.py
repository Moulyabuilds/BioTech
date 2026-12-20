
from pathlib import Path

data = Path("fingerprint_packets.bin").read_bytes()

pos = 0
packets = 0
image = bytearray()
end_found = False

while pos + 9 <= len(data):
    start = data.find(b"\xEF\x01", pos)
    if start == -1 or start + 9 > len(data):
        break

    packet_id = data[start + 6]
    length = int.from_bytes(data[start + 7:start + 9], "big")
    packet_end = start + 9 + length

    if packet_id not in (0x07, 0x02, 0x08) or packet_end > len(data):
        pos = start + 2
        continue

    packet = data[start:packet_end]
    packets += 1

    if packet_id in (0x02, 0x08):
        image.extend(packet[9:-2])

    if packet_id == 0x08:
        end_found = True

    pos = packet_end

print("Packets:", packets)
print("Image bytes:", len(image))
print("End packet:", end_found)

Path("fingerprint_image.raw").write_bytes(image)
