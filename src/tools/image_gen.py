"""ImageGen v1. Eight bytes, top row first, high bit left, one means white."""
from io import BytesIO
from PIL import Image
from src.world_model.shutter import raw_bytes

SIZE = (8, 8)
MAX_FILE = 4 * 1024 * 1024


def encode(source):
    """Accept raw rows, an encoded PNG/JPEG, or an environment-owned PIL image."""
    if isinstance(source, list):
        if len(source) != 8 or any(type(b) is not int or not 0 <= b <= 255 for b in source):
            raise ValueError("Expected eight row values from 0 through 255")
        return bytes(source)
    if isinstance(source, (bytes, bytearray)):
        if len(source) == 8:
            return bytes(source)
        if not 0 < len(source) <= MAX_FILE:
            raise ValueError("Expected eight rows or a PNG/JPEG up to 4 MiB")
        try:
            with Image.open(BytesIO(source), formats=("PNG", "JPEG")) as image:
                return encode(image)
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Invalid or oversized still image") from exc
    if not isinstance(source, Image.Image):
        raise TypeError("Expected image bytes or a PIL image")
    if source.width * source.height > 4096**2 or getattr(source, "is_animated", False):
        raise ValueError("Expected a single image up to 16 megapixels")
    rgba = source.convert("RGBA")
    background = Image.new("L", source.size, 0)
    background.paste(rgba.convert("L"), mask=rgba.getchannel("A"))
    return background.resize(SIZE, Image.Resampling.BOX).convert("1", dither=Image.Dither.NONE).tobytes()


def render(rows):
    if not isinstance(rows, bytes) or len(rows) != 8:
        raise ValueError("Expected eight bytes")
    file = BytesIO()
    Image.frombytes("1", SIZE, rows).save(file, format="PNG")
    return file.getvalue()


def generate(tokens):
    """Concatenate shutter tokens without spaces. No model-selected file paths."""
    data = bytearray()
    for token in tokens:
        try:
            chunk = raw_bytes(token)
        except ValueError:
            chunk = token.encode("utf8", errors="replace")
        data.extend(chunk[:8-len(data)])
        if len(data) == 8:
            break
    if not data:
        raise ValueError("Empty image draft")
    rows = bytes(data).ljust(8, b"\0")
    return rows, render(rows)
