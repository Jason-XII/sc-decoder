import struct
import os
import io
import zstandard as zstd


class Reader:
    """Little-endian binary reader for SC tag streams."""
    def __init__(self, data, endian='little'):
        self.buf = io.BytesIO(data)
        self.endian = endian
        self._e = '<' if endian == 'little' else '>'

    def tell(self): return self.buf.tell()
    def read(self, n): return self.buf.read(n)

    def u8(self): return struct.unpack('B', self.buf.read(1))[0]
    def i8(self): return struct.unpack('b', self.buf.read(1))[0]
    def u16(self): return struct.unpack(f'{self._e}H', self.buf.read(2))[0]
    def i16(self): return struct.unpack(f'{self._e}h', self.buf.read(2))[0]
    def u32(self): return struct.unpack(f'{self._e}I', self.buf.read(4))[0]
    def i32(self): return struct.unpack(f'{self._e}i', self.buf.read(4))[0]

    def twip(self):
        """Read int32 and divide by 20 (Supercell twips)."""
        return self.i32() / 20

    def string(self):
        """Read SC string: 1-byte length, then chars. 0xFF = empty."""
        length = self.u8()
        if length == 0xFF:
            return ""
        return self.read(length).decode('ascii')


def load_sc(path):
    """
    Load and decompress an SC file.
    Returns decompressed tag-stream data.
    """
    with open(path, 'rb') as f:
        data = f.read()

    if data[:2] != b'SC':
        raise ValueError(f"Bad magic: {data[:2]}")

    # Version is big-endian int32
    outer_ver = struct.unpack_from('>I', data, 2)[0]

    if outer_ver == 4:
        # SC version 3/4: read inner version, hash, then Zstd
        inner_ver = struct.unpack_from('>I', data, 6)[0]
        hash_len = struct.unpack_from('>I', data, 10)[0]
        compressed = data[14 + hash_len:]
    else:
        # SC version 5+: read metadata length (LE), skip metadata, then Zstd
        meta_len = struct.unpack_from('<I', data, 6)[0]
        compressed = data[10 + meta_len:]

    dctx = zstd.ZstdDecompressor()
    return dctx.decompress(compressed)


def load_texture_info(tex_path):
    """Load texture metadata from _tex.sc file. Returns list of (width, height).

    Handles two formats:
      - KTX container with ASTC (most _tex.sc files)
      - Tag-stream with raw pixel data (older/lowres files)
    """
    tex_data = load_sc(tex_path)

    # Detect KTX format: signature at offset 14
    if len(tex_data) > 78 and tex_data[14:26] == b'\xabKTX 11\xbb\r\n\x1a\n':
        ktx = tex_data[14:]
        endian = struct.unpack_from('<I', ktx, 12)[0]
        e = '<' if endian == 0x04030201 else '>'
        width = struct.unpack_from(f'{e}I', ktx, 36)[0]
        height = struct.unpack_from(f'{e}I', ktx, 40)[0]
        return [(width, height)]

    # Tag-stream format
    reader = Reader(tex_data)
    textures = []
    while True:
        if reader.tell() >= len(tex_data):
            break
        tag = reader.u8()
        if tag == 0:
            break
        length = reader.u32()
        if tag in TEXTURE_TAGS:
            pixel_type = reader.u8()
            width = reader.u16()
            height = reader.u16()
            textures.append((width, height))
            reader.read(length - 5)
        else:
            reader.read(length)
    return textures


# ── Header parser ───────────────────────────────────────────────────

def parse_header(reader):
    """Parse the SC header from the tag stream."""
    shape_count = reader.u16()
    movie_clip_count = reader.u16()
    texture_count = reader.u16()
    text_field_count = reader.u16()
    matrix_count = reader.u16()
    color_transform_count = reader.u16()

    # Skip 5 bytes
    reader.u32()  # unknown
    reader.i8()   # unknown

    export_count = reader.u16()

    export_ids = [reader.u16() for _ in range(export_count)]
    export_names = [reader.string() for _ in range(export_count)]

    return {
        'shape_count': shape_count,
        'movie_clip_count': movie_clip_count,
        'texture_count': texture_count,
        'text_field_count': text_field_count,
        'matrix_count': matrix_count,
        'color_transform_count': color_transform_count,
        'export_count': export_count,
        'export_ids': export_ids,
        'export_names': export_names,
    }


# ── Tag stream parser ───────────────────────────────────────────────

TEXTURE_TAGS = {1, 16, 28, 29, 34, 19, 24, 27, 45, 47}
SHAPE_TAGS = {2, 18}
MOVIECLIP_TAGS = {3, 10, 12, 14, 35, 49}
MATRIX_TAGS = {8, 36}


def parse_tags(reader, header, texture_dims):
    """
    Parse the tag stream into shapes, movieclips, matrices, colors.

    Returns (shapes, movieclips, matrices, colors).
    """
    shapes = {}
    movieclips = {}
    matrices = []
    colors = []
    matrix_bank = {'matrices': [], 'colors': []}

    shape_idx = 0
    mc_idx = 0
    mat_idx = 0
    tex_idx = 0

    while True:
        tag = reader.u8()
        length = reader.u32()

        if tag == 0:
            break
        elif tag in TEXTURE_TAGS:
            # Skip texture data (loaded separately from _tex.sc)
            pixel_type = reader.u8()
            width = reader.u16()
            height = reader.u16()
            # pixel data follows but we don't need it
            reader.read(length - 5)
            tex_idx += 1
        elif tag in SHAPE_TAGS:
            shape = parse_shape(reader, tag, texture_dims)
            shapes[str(shape['id'])] = shape['regions']
            shape_idx += 1
        elif tag in MOVIECLIP_TAGS:
            mc = parse_movieclip(reader, tag)
            movieclips[str(mc['id'])] = {
                'frame_rate': mc['fps'],
                'binds': mc['binds'],
                'frames': mc['frames'],
            }
            mc_idx += 1
        elif tag in MATRIX_TAGS:
            m = parse_matrix(reader, tag)
            matrices.append(m)
            mat_idx += 1
        elif tag == 7 or tag == 9:  # Color transform
            ct = parse_color_transform(reader, length)
            colors.append(ct)
        elif tag == 26:
            pass  # has_texture = False
        elif tag == 30:
            pass  # highres/lowres texture switch
        elif tag == 42:
            # New matrix bank
            matrix_count = reader.u16()
            color_count = reader.u16()
            matrix_bank = {'matrices': [None] * matrix_count,
                          'colors': [None] * color_count}
            mat_idx = 0
        else:
            reader.read(length)

    return shapes, movieclips, matrices, colors


# ── Shape parser ────────────────────────────────────────────────────

def parse_shape(reader, tag, texture_dims):
    """Parse a shape tag (2 or 18)."""
    shape_id = reader.u16()
    reader.u16()  # region_count (unused, we parse until tag 0)

    if tag == 18:
        reader.u16()  # point_count (unused)

    regions = []
    while True:
        region_tag = reader.u8()
        region_length = reader.u32()

        if region_tag == 0:
            break
        elif region_tag in (4, 17, 22):
            texture_index = reader.u8()

            point_count = 4
            if region_tag != 4:
                point_count = reader.u8()

            # XY coordinates (int32 / 20 = twips)
            xy_points = []
            for _ in range(point_count):
                x = reader.i32() / 20
                y = reader.i32() / 20
                xy_points.append((x, y))

            # UV coordinates (ushort, normalized differently per tag)
            uv_points = []
            tex_w, tex_h = (512, 512)  # Default
            if texture_index < len(texture_dims):
                tex_w, tex_h = texture_dims[texture_index]

            for _ in range(point_count):
                raw_u = reader.u16()
                raw_v = reader.u16()

                # SC UV formulas (produce pixel coordinates):
                #   tag 4:  u_px = raw * 0xFFFF / tex_width
                #   tag 17/22: u_px = raw * tex_width / 0xFFFF
                # Reference JSON normalizes to [0,1]: u = u_px / tex_width
                if region_tag == 4:
                    # raw is pixel coord → normalize
                    u = raw_u / tex_w
                    v = raw_v / tex_h
                else:
                    # raw is [0,65535] → normalize to [0,1]
                    u = raw_u / 65535.0
                    v = raw_v / 65535.0
                is_normalized = True

                uv_points.append((u, v))

            # Build region
            points = []
            for (x, y), (u, v) in zip(xy_points, uv_points):
                points.append({
                    'x': round(x, 4),
                    'y': round(y, 4),
                    'u': round(u, 6),
                    'v': round(v, 6),
                })

            regions.append({
                'texture_index': texture_index,
                'is_normalized': is_normalized,
                'points': points,
            })
        else:
            reader.read(region_length)

    return {'id': shape_id, 'regions': regions}


# ── MovieClip parser ────────────────────────────────────────────────

def parse_movieclip(reader, tag):
    """Parse a movieclip tag (3, 10, 12, 14, 35, 49)."""
    clip_id = reader.u16()
    fps = reader.i8()
    frame_count = reader.u16()

    frame_elements = []  # List of (child_index, matrix_index, color_index)

    if tag not in (3, 14):
        if tag == 49:
            reader.u8()  # unknown

        transforms_count = reader.u32()
        for _ in range(transforms_count):
            child_index = reader.u16()
            matrix_index = reader.u16()
            color_index = reader.u16()
            frame_elements.append((child_index, matrix_index, color_index))

    binds_count = reader.u16()
    bind_ids = [reader.u16() for _ in range(binds_count)]

    blends = []
    if tag in (12, 35, 49):
        blends = [reader.i8() for _ in range(binds_count)]

    bind_names = [reader.string() for _ in range(binds_count)]

    # Build binds
    binds = []
    for i in range(binds_count):
        bind = {'id': bind_ids[i], 'blend': None, 'name': None}
        if blends:
            blend_map = {8: 'add', 4: 'multiply', 10: 'screen'}
            bind['blend'] = blend_map.get(blends[i])
        if bind_names[i]:
            bind['name'] = bind_names[i]
        binds.append(bind)

    # Parse frames
    elements_used = 0
    frames = []
    matrix_bank_index = 0

    while True:
        frame_tag = reader.u8()
        frame_length = reader.i32()

        if frame_tag == 0:
            break
        elif frame_tag == 11:
            elem_count = reader.i16()
            label = reader.string()

            frame_elements_slice = frame_elements[
                elements_used:elements_used + elem_count
            ]
            elements_used += elem_count

            frame = {}
            if label:
                frame['name'] = label
            frame['elements'] = []
            for child_idx, matrix_idx, color_idx in frame_elements_slice:
                el = {'bind': child_idx}
                if matrix_idx != 65535:
                    el['matrix'] = matrix_idx
                else:
                    el['matrix'] = 65535
                if color_idx != 65535:
                    el['color'] = color_idx
                else:
                    el['color'] = 65535
                frame['elements'].append(el)

            frames.append(frame)
        elif frame_tag == 41:
            matrix_bank_index = reader.u8()
        else:
            reader.read(frame_length)

    return {
        'id': clip_id,
        'fps': fps,
        'frame_count': frame_count,
        'binds': binds,
        'frames': frames,
    }


# ── Matrix and color transform parsers ──────────────────────────────

def parse_matrix(reader, tag):
    """Parse a 2x3 affine matrix tag (8 or 36)."""
    if tag == 8:
        divider = 1024.0
    elif tag == 36:
        divider = 65535.0
    else:
        divider = 1024.0

    a = reader.i32() / divider
    b = reader.i32() / divider
    c = reader.i32() / divider
    d = reader.i32() / divider
    tx = reader.twip()
    ty = reader.twip()

    return {'a': round(a, 6), 'b': round(b, 6), 'c': round(c, 6),
            'd': round(d, 6), 'tx': round(tx, 4), 'ty': round(ty, 4)}


def parse_color_transform(reader, tag_length=None):
    """Parse a color transform tag (7 or 9).

    ponytail: tag 9 is 7 bytes in some files (chr_bandit), 8 in others.
              The difference is whether a_add is included.
    """
    r_mul = reader.u8() / 255.0
    g_mul = reader.u8() / 255.0
    b_mul = reader.u8() / 255.0
    a_mul = reader.u8() / 255.0

    r_add = reader.i8()
    g_add = reader.i8()
    b_add = reader.i8()

    # a_add is optional — some files have 7-byte color tags
    a_add = 0
    if tag_length is None or tag_length >= 8:
        try:
            a_add = reader.i8()
        except Exception:
            a_add = 0

    return {
        'r_mul': round(r_mul, 4), 'g_mul': round(g_mul, 4),
        'b_mul': round(b_mul, 4), 'a_mul': round(a_mul, 4),
        'r_add': r_add, 'g_add': g_add, 'b_add': b_add, 'a_add': a_add,
    }


# ── Main converter ──────────────────────────────────────────────────

def decode_sc(sc_path, tex_path=None):
    """
    Decode an SC file and its companion _tex.sc file.

    Returns a dict with shapes, movieclips, matrices, colors, exports, textures.
    """
    data = load_sc(sc_path)

    # Load texture dimensions from _tex.sc (optional — knight uses normalized UVs)
    texture_dims = [(512, 512)]  # Default fallback
    if tex_path and os.path.exists(tex_path):
        try:
            dims = load_texture_info(tex_path)
            if dims:
                texture_dims = dims
        except Exception:
            pass  # Use default dims

    reader = Reader(data)
    header = parse_header(reader)

    shapes, movieclips, matrices, colors = parse_tags(reader, header, texture_dims)

    # Build export map
    export_map = {}
    for name, cid in zip(header['export_names'], header['export_ids']):
        export_map[name] = cid

    basename = os.path.basename(sc_path).replace('.sc', '')
    tex_basename = os.path.basename(tex_path).replace('.sc', '') if tex_path else f'{basename}_tex'
    textures = [f'{tex_basename}_0.png']

    return {
        'shapes': shapes,
        'movieclips': movieclips,
        'matrices': matrices,
        'colors': colors,
        'exports': export_map,
        'textures': textures,
    }

