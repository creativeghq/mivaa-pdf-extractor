READABLE_EXTS = frozenset({"png", "jpg", "jpeg", "webp", "gif"})
_PNG_SIGNATURE = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])


def screen_colour_jpeg(image_bytes):
    """A print-colour (CMYK) JPEG in screen colours, as the page itself renders it.

    Browsers and PIL convert CMYK without a profile, which turns beige and grey tiles green.
    """
    import pymupdf

    return pymupdf.Pixmap(pymupdf.csRGB, pymupdf.Pixmap(image_bytes)).tobytes("jpeg", jpg_quality=92)


def open_in_screen_colours(image_bytes):
    """Any downloaded image as RGB; a print-colour file goes through the same conversion as the PDF's."""
    import io

    from PIL import Image

    img = Image.open(io.BytesIO(image_bytes))
    if img.mode == "CMYK":
        img = Image.open(io.BytesIO(screen_colour_jpeg(image_bytes)))
    img.load()
    return img.convert("RGB")


def to_readable_image(image_bytes, image_ext, decode_to_png, components=3):
    """Re-encode an embedded image Claude cannot open (JPEG 2000, JBIG2, ...) as PNG.

    `decode_to_png` is only called for those formats and returns PNG bytes.
    """
    if image_ext.lower() in ("jpg", "jpeg") and components == 4:
        return screen_colour_jpeg(image_bytes), image_ext
    if image_ext.lower() in READABLE_EXTS:
        return image_bytes, image_ext
    return decode_to_png(), "png"


def sniff_media_type(image_bytes):
    """The media type Claude must be told, read from the bytes (never from the URL)."""
    if image_bytes.startswith(_PNG_SIGNATURE):
        return "image/png"
    if image_bytes[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"
