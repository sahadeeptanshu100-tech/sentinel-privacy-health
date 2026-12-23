"""Write the app icons (icon-192.png, icon-512.png) with no dependencies."""
import struct
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def png(path, size, bg=(16, 19, 26), fg=(79, 214, 205)):
    rows = []
    for y in range(size):
        row = b""
        for x in range(size):
            cx, cy = x - size / 2, y - size / 2
            r = (cx * cx + cy * cy) ** 0.5
            row += bytes(fg if (size * 0.30 < r < size * 0.38 or r < size * 0.13) else bg)
        rows.append(b"\x00" + row)
    raw = zlib.compress(b"".join(rows))

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", raw) + chunk(b"IEND", b""))


if __name__ == "__main__":
    png(HERE / "icon-192.png", 192)
    png(HERE / "icon-512.png", 512)
    print("icons written")
