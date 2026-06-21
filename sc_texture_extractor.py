#!/usr/bin/env python3
"""
Extract PNG texture atlases from Clash Royale _tex.sc files.

Handles two formats found in the APK:
  1. KTX container with ASTC-compressed pixel data (most _tex.sc files)
  2. Raw tag-stream textures (older/lowres _tex.sc files)

Usage:
  python sc_texture_extractor.py extracted/chr_knight_tex.sc -o output/
  python sc_texture_extractor.py extracted/ -o output/          # batch all _tex.sc
  python sc_texture_extractor.py extracted/chr_knight_tex.sc --info  # show info only
"""

import struct
import os
import sys
import io
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from sc_decoder import Reader, load_sc, parse_header

# ── Pixel format decoders ─────────────────────────────────────────────

def decode_rgba8888(data, width, height):
    """Raw RGBA8888 → RGBA bytes."""
    return data[:width * height * 4]

def decode_rgba4444(data, width, height):
    """RGBA4444 (2 bytes/pixel) → RGBA8888."""
    pixels = width * height
    out = bytearray(pixels * 4)
    for i in range(pixels):
        val = struct.unpack_from('<H', data, i * 2)[0]
        out[i*4]   = ((val >> 12) & 0xF) * 17
        out[i*4+1] = ((val >> 8)  & 0xF) * 17
        out[i*4+2] = ((val >> 4)  & 0xF) * 17
        out[i*4+3] = (val & 0xF) * 17
    return bytes(out)

def decode_rgb565(data, width, height):
    """RGB565 (2 bytes/pixel) → RGBA8888."""
    pixels = width * height
    out = bytearray(pixels * 4)
    for i in range(pixels):
        val = struct.unpack_from('<H', data, i * 2)[0]
        out[i*4]   = ((val >> 11) & 0x1F) * 8
        out[i*4+1] = ((val >> 5)  & 0x3F) * 4
        out[i*4+2] = (val & 0x1F) * 8
        out[i*4+3] = 255
    return bytes(out)

def decode_rgba5551(data, width, height):
    """RGBA5551 (2 bytes/pixel) → RGBA8888."""
    pixels = width * height
    out = bytearray(pixels * 4)
    for i in range(pixels):
        val = struct.unpack_from('<H', data, i * 2)[0]
        out[i*4]   = ((val >> 11) & 0x1F) * 8
        out[i*4+1] = ((val >> 6)  & 0x1F) * 8
        out[i*4+2] = ((val >> 1)  & 0x1F) * 8
        out[i*4+3] = (val & 1) * 255
    return bytes(out)

def decode_la88(data, width, height):
    """Luminance-Alpha 88 (2 bytes/pixel) → RGBA8888."""
    pixels = width * height
    out = bytearray(pixels * 4)
    for i in range(pixels):
        lum = data[i * 2]
        alpha = data[i * 2 + 1]
        out[i*4] = out[i*4+1] = out[i*4+2] = lum
        out[i*4+3] = alpha
    return bytes(out)

def decode_rgb888(data, width, height):
    """RGB888 → RGBA8888."""
    pixels = width * height
    out = bytearray(pixels * 4)
    for i in range(pixels):
        out[i*4]   = data[i * 3]
        out[i*4+1] = data[i * 3 + 1]
        out[i*4+2] = data[i * 3 + 2]
        out[i*4+3] = 255
    return bytes(out)

PIXEL_DECODERS = {
    0: decode_rgba8888,
    1: decode_rgba4444,
    2: decode_rgb565,
    3: decode_rgba5551,
    4: decode_la88,
    6: decode_rgba8888,
    10: decode_rgb888,
}


# ── KTX / ASTC extraction ─────────────────────────────────────────────

ASTC_BLOCK_SIZES = {
    0x93B0: (4, 4),   0x93B1: (5, 4),   0x93B2: (5, 5),
    0x93B3: (6, 5),   0x93B4: (6, 6),   0x93B5: (8, 5),
    0x93B6: (8, 6),   0x93B7: (8, 8),   0x93B8: (10, 5),
    0x93B9: (10, 6),  0x93BA: (10, 8),  0x93BB: (10, 10),
    0x93BC: (12, 10), 0x93BD: (12, 12),
}

def parse_ktx(data, ktx_offset=14):
    """Parse KTX container and return (pixels_rgba, width, height)."""
    ktx = data[ktx_offset:]

    endian = struct.unpack_from('<I', ktx, 12)[0]
    e = '<' if endian == 0x04030201 else '>'

    gl_internal_fmt = struct.unpack_from(f'{e}I', ktx, 28)[0]
    width = struct.unpack_from(f'{e}I', ktx, 36)[0]
    height = struct.unpack_from(f'{e}I', ktx, 40)[0]
    bytes_of_kv = struct.unpack_from(f'{e}I', ktx, 60)[0]

    image_offset = 64 + bytes_of_kv
    mip0_size = struct.unpack_from(f'{e}I', ktx, image_offset)[0]
    mip0_data = ktx[image_offset + 4 : image_offset + 4 + mip0_size]

    if gl_internal_fmt in ASTC_BLOCK_SIZES:
        bx, by = ASTC_BLOCK_SIZES[gl_internal_fmt]
        import astc_decomp
        pixels = astc_decomp.decompress_astc(mip0_data, width, height, bx, by)
        return pixels, width, height
    elif gl_internal_fmt in (0x8058, 0x1908):
        return mip0_data[:width * height * 4], width, height
    elif gl_internal_fmt in (0x8051, 0x1907):
        return decode_rgb888(mip0_data, width, height), width, height
    else:
        raise ValueError(f"Unsupported KTX internal format: 0x{gl_internal_fmt:04X}")


# ── Tag-stream texture extraction ─────────────────────────────────────

TEXTURE_TAGS = {1, 16, 28, 29, 34, 19, 24, 27, 45, 47}

def extract_textures_tagstream(data, output_dir, basename):
    """Extract textures from a tag-stream _tex.sc file (older format).

    Unlike KTX (one big atlas), tag-stream files contain multiple individual
    textures. Each texture tag has pixel_type, width, height, then raw pixel data.
    """
    tex_idx = 0
    pos = 0
    paths = []

    while pos < len(data) - 9:
        tag = data[pos]
        pos += 1
        length = struct.unpack_from('<I', data, pos)[0]
        pos += 4

        if tag == 0:
            break

        if tag in TEXTURE_TAGS:
            pixel_type = data[pos]
            width = struct.unpack_from('<H', data, pos + 1)[0]
            height = struct.unpack_from('<H', data, pos + 3)[0]
            pixel_data = data[pos + 5 : pos + length]

            decoder = PIXEL_DECODERS.get(pixel_type)
            if decoder and width > 0 and height > 0:
                try:
                    rgba = decoder(pixel_data, width, height)
                    img = Image.frombytes('RGBA', (width, height), rgba)
                    out_path = os.path.join(output_dir, f'{basename}_{tex_idx}.png')
                    img.save(out_path)
                    paths.append(out_path)
                    tex_idx += 1
                except Exception:
                    pass

            pos = pos + length
        else:
            pos += length

    return paths


# ── Crop to content ───────────────────────────────────────────────────

def crop_to_content(img):
    """Crop RGBA image to non-transparent bounding box."""
    arr = np.array(img)
    alpha = arr[:, :, 3]
    nonzero = np.where(alpha > 0)
    if len(nonzero[0]) == 0:
        return img
    min_y, max_y = nonzero[0].min(), nonzero[0].max()
    min_x, max_x = nonzero[1].min(), nonzero[1].max()
    pad = 2
    min_x = max(0, int(min_x) - pad)
    min_y = max(0, int(min_y) - pad)
    max_x = min(img.width, int(max_x) + pad + 1)
    max_y = min(img.height, int(max_y) + pad + 1)
    return img.crop((min_x, min_y, max_x, max_y))


# ── Main extraction ───────────────────────────────────────────────────

def extract_tex(path, output_dir='output'):
    """Extract texture atlas from a _tex.sc file. Returns (atlas_path, width, height)."""
    data = load_sc(path)
    basename = os.path.basename(path).replace('.sc', '')
    os.makedirs(output_dir, exist_ok=True)

    # Detect format: KTX has signature at offset 14
    is_ktx = len(data) > 78 and data[14:26] == b'\xabKTX 11\xbb\r\n\x1a\n'

    if is_ktx:
        pixels, width, height = parse_ktx(data)
        img = Image.frombytes('RGBA', (width, height), pixels)

        # Crop ASTC padding (KTX dims are padded to block alignment)
        img = crop_to_content(img)

        out_path = os.path.join(output_dir, f'{basename}_0.png')
        img.save(out_path)
        print(f"  KTX/ASTC → {out_path} ({img.width}x{img.height})")
        return out_path, img.width, img.height

    else:
        # Tag-stream format (older files)
        paths = extract_textures_tagstream(data, output_dir, basename)
        if not paths:
            try:
                reader = Reader(data)
                parse_header(reader)
                paths = extract_textures_tagstream(
                    data[reader.tell():], output_dir, basename
                )
            except Exception:
                paths = []
        if paths:
            print(f"  Tag-stream → {len(paths)} textures to {output_dir}/")
            img = Image.open(paths[0])
            return paths[0], img.width, img.height
        else:
            raise ValueError(f"No extractable textures found in {path}")

