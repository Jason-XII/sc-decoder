"""
Pre-render Clash Royale SC animations to sprite sheets.

Reads SC JSON data + individual shape textures, renders each animation
frame to a PNG, and assembles sprite sheets for pygame consumption.

ponytail: centroid-based texture placement instead of full mesh warp.
           Add proper perspective warp if edge artifacts appear.
"""

import json
import os
import math
import re
import numpy as np
from PIL import Image
from PIL import ImageDraw

_DEFAULT_ASSETS_DIR = os.path.join(os.path.dirname(__file__), 'public', 'assets', 'sc')
_DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'sprites')

ASSETS_DIR = _DEFAULT_ASSETS_DIR
OUTPUT_DIR = _DEFAULT_OUTPUT_DIR
CELL_PADDING = 16


def set_dirs(assets_dir=None, output_dir=None):
    """Override default asset/output directories for pipeline use."""
    global ASSETS_DIR, OUTPUT_DIR
    if assets_dir is not None:
        ASSETS_DIR = assets_dir
    if output_dir is not None:
        OUTPUT_DIR = output_dir


# Mirror mapping for flipX directions (from SCRenderer.ts)
# When a character faces left (dirs 1,4,9), we use the mirrored
# direction's sprite and flip horizontally.
FLIP_MIRROR = {'1': '3', '4': '6', '9': '7'}
FLIP_DIRECTIONS = {'1', '4', '9'}


def load_sc_data(char_id):
    """Load the full SC JSON for a character."""
    path = os.path.join(ASSETS_DIR, f'{char_id}.json')
    with open(path) as f:
        data = json.load(f)
    data['_asset_id'] = char_id
    return data


def get_tex_dir(char_id):
    """Get path to individual shape textures directory."""
    return os.path.join(ASSETS_DIR, f'{char_id}_tex')


def load_shape_texture(tex_dir, shape_id, part_idx=0, data=None, atlas_cache=None):
    """Load a shape part's texture. Tries individual PNG first,
    falls back to extracting from atlas using UV coordinates.

    Returns PIL Image or None.
    """
    # Try individual texture file first
    path = os.path.join(tex_dir, f'{shape_id}_{part_idx}.png')
    if os.path.exists(path):
        return Image.open(path).convert('RGBA')

    # Fallback: extract from atlas using UV coordinates
    if data is None or atlas_cache is None:
        return None

    shape_key = str(shape_id)
    if shape_key not in data['shapes']:
        return None

    parts = data['shapes'][shape_key]
    if part_idx >= len(parts):
        return None

    part = parts[part_idx]
    tex_index = part.get('texture_index', 0)
    textures = data.get('textures', [])

    if tex_index >= len(textures):
        return None

    atlas_name = textures[tex_index]
    if atlas_name not in atlas_cache:
        atlas_path = os.path.join(ASSETS_DIR, atlas_name)
        if not os.path.exists(atlas_path):
            return None
        atlas_cache[atlas_name] = Image.open(atlas_path).convert('RGBA')

    atlas = atlas_cache[atlas_name]
    pts = part['points']
    if not pts:
        return None

    # Compute UV bounding box in atlas pixels
    us = [p['u'] for p in pts]
    vs = [p['v'] for p in pts]

    if part.get('is_normalized', True):
        u_min = min(us) * atlas.width
        u_max = max(us) * atlas.width
        v_min = min(vs) * atlas.height
        v_max = max(vs) * atlas.height
    else:
        u_min, u_max = min(us), max(us)
        v_min, v_max = min(vs), max(vs)

    # Add 1px padding for edge artifacts
    u_min = max(0, int(u_min) - 1)
    u_max = min(atlas.width, int(u_max) + 2)
    v_min = max(0, int(v_min) - 1)
    v_max = min(atlas.height, int(v_max) + 2)

    if u_max <= u_min or v_max <= v_min:
        return None

    return atlas.crop((u_min, v_min, u_max, v_max))


def compute_scale_factor(data, tex_dir, atlas_cache=None):
    """Compute world-coord to texture-pixel scale factor.

    Sample shapes that have both world vertices and individual textures
    to find the average scale. Returns (scale_x, scale_y).
    """
    ratios_x, ratios_y = [], []
    for shape_id_str, parts in data['shapes'].items():
        for pi, part in enumerate(parts):
            tex = load_shape_texture(tex_dir, int(shape_id_str), pi, data, atlas_cache)
            if tex is None:
                continue
            xs = [p['x'] for p in part['points']]
            ys = [p['y'] for p in part['points']]
            world_w = max(xs) - min(xs)
            world_h = max(ys) - min(ys)
            if world_w > 0.1 and world_h > 0.1:
                ratios_x.append(tex.width / world_w)
                ratios_y.append(tex.height / world_h)

    if not ratios_x:
        return 1.0, 1.0

    # Use median to avoid outliers
    ratios_x.sort()
    ratios_y.sort()
    mid = len(ratios_x) // 2
    return ratios_x[mid], ratios_y[mid]


def crop_to_content(img):
    """Crop an RGBA image to its non-transparent bounding box."""
    arr = np.array(img)
    alpha = arr[:, :, 3]
    nonzero = np.where(alpha > 0)
    if len(nonzero[0]) == 0:
        return img  # Fully transparent, return as-is
    min_y, max_y = nonzero[0].min(), nonzero[0].max()
    min_x, max_x = nonzero[1].min(), nonzero[1].max()
    return img.crop((min_x, min_y, max_x + 1, max_y + 1))


def crop_to_content_with_offset(img, ox, oy):
    """Crop an RGBA image and adjust its world-space top-left offset."""
    arr = np.array(img)
    alpha = arr[:, :, 3]
    nonzero = np.where(alpha > 0)
    if len(nonzero[0]) == 0:
        return img, ox, oy
    min_y, max_y = nonzero[0].min(), nonzero[0].max()
    min_x, max_x = nonzero[1].min(), nonzero[1].max()
    cropped = img.crop((min_x, min_y, max_x + 1, max_y + 1))
    return cropped, ox + int(min_x), oy + int(min_y)


def apply_color_transform(img, data, color_id):
    """Apply color mul/add transform to an RGBA PIL Image. Returns new Image."""
    if color_id is None or color_id == 65535:
        return img.copy()
    colors = data.get('colors')
    if not colors or color_id >= len(colors):
        return img.copy()
    ct = colors[color_id]
    if ct is None:
        return img.copy()

    r_mul = ct.get('r_mul', 1.0)
    g_mul = ct.get('g_mul', 1.0)
    b_mul = ct.get('b_mul', 1.0)
    a_mul = ct.get('a_mul', 1.0)
    r_add = ct.get('r_add', 0)
    g_add = ct.get('g_add', 0)
    b_add = ct.get('b_add', 0)

    if a_mul <= 0.01:
        # Fully hidden
        arr = np.array(img)
        arr[:, :, 3] = 0
        return Image.fromarray(arr, 'RGBA')

    if r_mul == 1.0 and g_mul == 1.0 and b_mul == 1.0 and a_mul == 1.0 and \
       r_add == 0 and g_add == 0 and b_add == 0:
        return img.copy()

    arr = np.array(img).astype(np.float32)
    arr[:, :, 0] = np.clip(arr[:, :, 0] * r_mul + r_add, 0, 255)
    arr[:, :, 1] = np.clip(arr[:, :, 1] * g_mul + g_add, 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * b_mul + b_add, 0, 255)
    arr[:, :, 3] = np.clip(arr[:, :, 3] * a_mul, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), 'RGBA')


def apply_blend(base, overlay, blend_mode):
    """Composite overlay onto base with the given blend mode. Modifies base in place."""
    if blend_mode is None or blend_mode == 'normal':
        base.paste(overlay, (0, 0), overlay)
        return

    # For blend modes, we need pixel-level math
    base_arr = np.array(base).astype(np.float32)
    overlay_arr = np.array(overlay).astype(np.float32)

    # Only blend where overlay has alpha
    mask = overlay_arr[:, :, 3:4] / 255.0

    if blend_mode == 'add':
        blended = np.clip(base_arr + overlay_arr * mask, 0, 255)
    elif blend_mode == 'multiply':
        blended = base_arr * (1 - mask) + (base_arr * overlay_arr / 255.0) * mask
    elif blend_mode == 'screen':
        inv = (255 - base_arr) * (255 - overlay_arr) / 255.0
        blended = base_arr * (1 - mask) + (255 - inv) * mask
    else:
        blended = base_arr * (1 - mask) + overlay_arr * mask

    base_arr[:] = blended
    # Write back
    result = Image.fromarray(base_arr.astype(np.uint8), 'RGBA')
    base.paste(result)


def compose_matrix(parent, child):
    """Return parent * child using the same affine layout as Pixi.Matrix."""
    return {
        'a': parent['a'] * child['a'] + parent['c'] * child['b'],
        'b': parent['b'] * child['a'] + parent['d'] * child['b'],
        'c': parent['a'] * child['c'] + parent['c'] * child['d'],
        'd': parent['b'] * child['c'] + parent['d'] * child['d'],
        'tx': parent['a'] * child['tx'] + parent['c'] * child['ty'] + parent['tx'],
        'ty': parent['b'] * child['tx'] + parent['d'] * child['ty'] + parent['ty'],
    }


def polygon_area(points):
    """Signed area of a 2D polygon."""
    area = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return area * 0.5


def point_in_triangle(p, a, b, c):
    """Return True when p is inside triangle abc."""
    px, py = p
    ax, ay = a
    bx, by = b
    cx, cy = c
    v0x, v0y = cx - ax, cy - ay
    v1x, v1y = bx - ax, by - ay
    v2x, v2y = px - ax, py - ay
    dot00 = v0x * v0x + v0y * v0y
    dot01 = v0x * v1x + v0y * v1y
    dot02 = v0x * v2x + v0y * v2y
    dot11 = v1x * v1x + v1y * v1y
    dot12 = v1x * v2x + v1y * v2y
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-8:
        return False
    inv = 1.0 / denom
    u = (dot11 * dot02 - dot01 * dot12) * inv
    v = (dot00 * dot12 - dot01 * dot02) * inv
    return u >= -1e-6 and v >= -1e-6 and (u + v) <= 1.0 + 1e-6


def triangulate_polygon(points):
    """Ear-clip a simple polygon. Falls back to a triangle fan if needed."""
    n = len(points)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]

    indices = list(range(n))
    if polygon_area(points) < 0:
        indices.reverse()

    triangles = []
    guard = 0
    while len(indices) > 3 and guard < n * n:
        guard += 1
        clipped = False
        m = len(indices)
        for pos in range(m):
            i_prev = indices[(pos - 1) % m]
            i_curr = indices[pos]
            i_next = indices[(pos + 1) % m]
            a = points[i_prev]
            b = points[i_curr]
            c = points[i_next]

            cross = ((b[0] - a[0]) * (c[1] - a[1]) -
                     (b[1] - a[1]) * (c[0] - a[0]))
            if cross <= 1e-8:
                continue

            contains = False
            for idx in indices:
                if idx in (i_prev, i_curr, i_next):
                    continue
                if point_in_triangle(points[idx], a, b, c):
                    contains = True
                    break
            if contains:
                continue

            triangles.append((i_prev, i_curr, i_next))
            del indices[pos]
            clipped = True
            break

        if not clipped:
            return [(0, i, i + 1) for i in range(1, n - 1)]

    if len(indices) == 3:
        triangles.append(tuple(indices))
    return triangles


def affine_coeffs(dst_tri, src_tri):
    """Compute PIL affine coefficients mapping destination pixels to source."""
    dst = np.array([
        [dst_tri[0][0], dst_tri[0][1], 1.0],
        [dst_tri[1][0], dst_tri[1][1], 1.0],
        [dst_tri[2][0], dst_tri[2][1], 1.0],
    ], dtype=np.float64)
    src_x = np.array([src_tri[0][0], src_tri[1][0], src_tri[2][0]], dtype=np.float64)
    src_y = np.array([src_tri[0][1], src_tri[1][1], src_tri[2][1]], dtype=np.float64)
    try:
        coeff_x = np.linalg.solve(dst, src_x)
        coeff_y = np.linalg.solve(dst, src_y)
    except np.linalg.LinAlgError:
        return None
    return (coeff_x[0], coeff_x[1], coeff_x[2],
            coeff_y[0], coeff_y[1], coeff_y[2])


def warp_triangle(atlas, src_tri, dst_tri, size):
    """Texture-map one source triangle from atlas into a transparent image."""
    min_x = max(0, int(math.floor(min(x for x, _ in dst_tri))) - 1)
    min_y = max(0, int(math.floor(min(y for _, y in dst_tri))) - 1)
    max_x = min(size[0], int(math.ceil(max(x for x, _ in dst_tri))) + 1)
    max_y = min(size[1], int(math.ceil(max(y for _, y in dst_tri))) + 1)
    if max_x <= min_x or max_y <= min_y:
        return None, (0, 0)

    local_dst = [(x - min_x, y - min_y) for x, y in dst_tri]
    coeffs = affine_coeffs(local_dst, src_tri)
    if coeffs is None:
        return None, (0, 0)

    width = max_x - min_x
    height = max_y - min_y
    patch = atlas.transform(
        (width, height),
        Image.AFFINE,
        coeffs,
        resample=Image.BICUBIC,
    )
    mask = Image.new('L', (width, height), 0)
    ImageDraw.Draw(mask).polygon(local_dst, fill=255)
    patch.putalpha(Image.composite(patch.getchannel('A'), Image.new('L', (width, height), 0), mask))
    return patch, (min_x, min_y)


def render_shape(data, tex_dir, shape_id, matrix, color_id, scale_x, scale_y,
                 atlas_cache=None):
    """Render a shape mesh to a PIL Image with transform applied.

    Returns (image, offset_x, offset_y) where offset is the position
    of the image's top-left corner in the output coordinate system
    (scaled world coords).
    """
    shape_key = str(shape_id)
    if shape_key not in data['shapes']:
        return None, 0, 0

    shape_parts = data['shapes'][shape_key]
    if not shape_parts:
        return None, 0, 0

    if atlas_cache is None:
        atlas_cache = {}

    triangles = []
    min_x, min_y = float('inf'), float('inf')
    max_x, max_y = float('-inf'), float('-inf')

    for pi, part in enumerate(shape_parts):
        tex_index = part.get('texture_index', 0)
        textures = data.get('textures', [])
        if tex_index >= len(textures):
            continue

        atlas_name = textures[tex_index]
        if atlas_name not in atlas_cache:
            atlas_path = os.path.join(ASSETS_DIR, atlas_name)
            if not os.path.exists(atlas_path):
                continue
            atlas_cache[atlas_name] = Image.open(atlas_path).convert('RGBA')
        atlas = atlas_cache[atlas_name]

        pts = part['points']
        if len(pts) < 3:
            continue

        dst_points = []
        src_points = []
        for p in pts:
            tx = matrix['a'] * p['x'] + matrix['c'] * p['y'] + matrix['tx']
            ty = matrix['b'] * p['x'] + matrix['d'] * p['y'] + matrix['ty']
            dst = (tx * scale_x, ty * scale_y)
            if part.get('is_normalized', True):
                src = (p['u'] * atlas.width, p['v'] * atlas.height)
            else:
                src = (p['u'], p['v'])
            dst_points.append(dst)
            src_points.append(src)

        for tri in triangulate_polygon(dst_points):
            dst_tri = [dst_points[i] for i in tri]
            src_tri = [src_points[i] for i in tri]
            if abs(polygon_area(dst_tri)) < 1e-4:
                continue
            triangles.append((atlas, src_tri, dst_tri))
            min_x = min(min_x, *(p[0] for p in dst_tri))
            min_y = min(min_y, *(p[1] for p in dst_tri))
            max_x = max(max_x, *(p[0] for p in dst_tri))
            max_y = max(max_y, *(p[1] for p in dst_tri))

    if not triangles:
        return None, 0, 0

    min_x = math.floor(min_x) - 2
    min_y = math.floor(min_y) - 2
    max_x = math.ceil(max_x) + 2
    max_y = math.ceil(max_y) + 2
    canvas_w = max(1, max_x - min_x)
    canvas_h = max(1, max_y - min_y)
    canvas = Image.new('RGBA', (canvas_w, canvas_h), (0, 0, 0, 0))

    for atlas, src_tri, dst_tri in triangles:
        shifted = [(x - min_x, y - min_y) for x, y in dst_tri]
        patch, offset = warp_triangle(atlas, src_tri, shifted, (canvas_w, canvas_h))
        if patch is None:
            continue
        if color_id is not None and color_id != 65535:
            patch = apply_color_transform(patch, data, color_id)
        canvas.paste(patch, offset, patch)

    return canvas, min_x, min_y


def render_movieclip(data, tex_dir, clip_id, frame_idx, parent_matrix,
                     color_trans, scale_x, scale_y, global_frame_index=0,
                     blend_mode=None, atlas_cache=None):
    """Render a movieclip frame to a PIL Image.

    Returns (image, offset_x, offset_y) in scaled-world coords.
    """
    clip_key = str(clip_id)
    if clip_key not in data['movieclips']:
        return None, 0, 0

    clip = data['movieclips'][clip_key]
    frames = clip['frames']
    if not frames:
        return None, 0, 0

    frame = frames[frame_idx % len(frames)]
    elements = frame.get('elements', [])
    if not elements:
        return None, 0, 0

    # Render all elements and composite
    element_images = []

    for el in elements:
        bind_idx = el['bind']
        if bind_idx >= len(clip['binds']):
            continue
        bind = clip['binds'][bind_idx]

        # Compute current matrix
        el_matrix = el.get('matrix', 65535)
        current_matrix = dict(parent_matrix)  # copy
        if el_matrix != 65535 and data.get('matrices') and el_matrix < len(data['matrices']):
            m = data['matrices'][el_matrix]
            if m:
                current_matrix = compose_matrix(parent_matrix, m)

        # Color: element overrides parent
        el_color = el.get('color', 65535)
        ct = el_color if el_color != 65535 else color_trans

        # Blend mode: bind overrides parent
        el_blend = bind.get('blend') or blend_mode

        child_id = bind['id']
        child_key = str(child_id)

        # Recurse or render shape
        if child_key in data.get('movieclips', {}):
            # Handle special named binds
            child_frame = frame_idx
            if bind.get('name') == 'king_idle':
                child_frame = global_frame_index

            img, ox, oy = render_movieclip(
                data, tex_dir, child_id, child_frame,
                current_matrix, ct, scale_x, scale_y,
                global_frame_index, el_blend, atlas_cache
            )
            if img:
                element_images.append((img, ox, oy, el_blend))
        elif child_key in data.get('shapes', {}):
            img, ox, oy = render_shape(
                data, tex_dir, child_id, current_matrix, ct,
                scale_x, scale_y, atlas_cache
            )
            if img:
                element_images.append((img, ox, oy, el_blend))

    if not element_images:
        return None, 0, 0

    # Compute composite bounds
    min_x = min(ox for _, ox, _, _ in element_images)
    min_y = min(oy for _, _, oy, _ in element_images)
    max_x = max(ox + img.width for img, ox, _, _ in element_images)
    max_y = max(oy + img.height for img, _, oy, _ in element_images)

    canvas_w = max_x - min_x
    canvas_h = max_y - min_y
    canvas = Image.new('RGBA', (canvas_w, canvas_h), (0, 0, 0, 0))

    for img, ox, oy, bm in element_images:
        paste_x = ox - min_x
        paste_y = oy - min_y
        if bm and bm != 'normal':
            # Create a temp canvas the size of the full canvas for blend math
            overlay_canvas = Image.new('RGBA', (canvas_w, canvas_h), (0, 0, 0, 0))
            overlay_canvas.paste(img, (paste_x, paste_y), img)
            apply_blend(canvas, overlay_canvas, bm)
        else:
            canvas.paste(img, (paste_x, paste_y), img)

    # ponytail: global offset tracks where the content sits relative to origin
    return canvas, min_x, min_y


def parse_export_name(export_name):
    """Parse an export name into (action, direction_suffix, is_enemy).

    Examples:
      'Knight_idle1_3' -> ('idle', '3', False)
      'Knight_enemy_run1_5' -> ('run', '5', True)
      'KingTower_blue' -> ('blue', None, False)
      'princess_tower_red_idle1_3' -> ('idle', '3', True)

    Pattern: [charPrefix_][enemy/red_][action]1_[direction]
    where [action] ends with '1' (seems to be a constant suffix)
    and [direction] is a single digit 1-9.
    """
    has_blue = '_blue_' in export_name
    is_enemy = '_enemy_' in export_name or export_name.endswith('_red') or '_red_' in export_name

    # Remove '_enemy' and '_red' markers for parsing
    cleaned = export_name.replace('_enemy', '').replace('_red', '')

    # ponytail: if char uses _blue_ naming (musketeer-style), strip _blue_ too
    cleaned = cleaned.replace('_blue', '')

    parts = cleaned.split('_')
    direction = None

    # The direction is always the last part if it's a single digit 1-9
    if parts and len(parts[-1]) == 1 and parts[-1] in '123456789':
        direction = parts[-1]
        parts = parts[:-1]

    # Now find the action: it's the last part that ends with '1'
    # (e.g., "idle1", "run1", "attack1").
    # Everything before it is the character prefix.
    if direction is not None:
        # Strip the trailing '1' from the action part to normalize
        if parts and parts[-1].endswith('1') and len(parts[-1]) > 1:
            action = parts[-1][:-1]  # Remove trailing '1'
        elif parts:
            action = parts[-1]
        else:
            action = 'unknown'
    else:
        # No direction — the whole thing is an action (e.g., "KingTower_blue")
        action = '_'.join(parts) if parts else export_name

    return action, direction, is_enemy, has_blue


def get_export_for_action(data, action, direction, is_red=False):
    """Find the export matching the given action+direction+team.

    For the 9-direction system, the export name is like:
      Knight_idle1_3  or  Knight_enemy_idle1_3

    When is_red=True, we look for exports containing '_enemy_' or '_red_'.
    For characters using _blue_ naming (musketeer-style), non-_blue_ exports
    are implicitly red.
    """
    # Check if this character uses _blue_ naming convention
    has_any_blue = any('_blue_' in k for k in data['exports'])

    for name, clip_id in data['exports'].items():
        parsed_action, parsed_dir, parsed_enemy, is_blue = parse_export_name(name)
        if parsed_action != action:
            continue
        if parsed_dir != direction:
            continue
        if parsed_enemy != is_red:
            continue
        # Handle musketeer-style naming: _blue_ exports are blue team,
        # non-_blue_ exports (without _enemy_/_red_) are red team
        if has_any_blue:
            if is_red and is_blue:
                continue  # Red team: skip _blue_ exports
            if not is_red and not is_blue:
                continue  # Blue team: skip non-_blue_ exports
        return name, clip_id
    return None, None


def render_animation(data, tex_dir, action, direction, is_red,
                     scale_x, scale_y, char_scale=1.0, atlas_cache=None):
    """Render all frames of an animation.

    For flipX directions (1, 4, 9), we look up the mirrored direction's
    export and flip the rendered frames horizontally — matching the
    SCRenderer.ts behavior.

    Returns list of (frame_image, offset_x, offset_y, frame_rate) tuples.
    """
    # Determine flipX and the actual export direction to use
    flip_x = direction in FLIP_DIRECTIONS
    lookup_dir = FLIP_MIRROR.get(direction, direction) if flip_x else direction

    export_name, clip_id = get_export_for_action(data, action, lookup_dir, is_red)
    if export_name is None and flip_x:
        export_name, clip_id = get_export_for_action(data, action, direction, is_red)
        if export_name is not None:
            flip_x = False
    if export_name is None:
        print(f"  Warning: no export for action={action} dir={lookup_dir} red={is_red}")
        return []

    clip_key = str(clip_id)
    if clip_key not in data['movieclips']:
        print(f"  Warning: clip {clip_id} not found for {export_name}")
        return []

    clip = data['movieclips'][clip_key]
    num_frames = len(clip['frames'])
    frame_rate = clip.get('frame_rate', 30)

    # Container scale (matches SCRenderer.updateEntity scaleMultiplier)
    parent_matrix = {
        'a': char_scale, 'b': 0.0,
        'c': 0.0, 'd': char_scale,
        'tx': 0.0, 'ty': 0.0
    }

    frames = []
    for fi in range(num_frames):
        img, ox, oy = render_movieclip(
            data, tex_dir, clip_id, fi, parent_matrix, None,
            scale_x, scale_y, 0, None, atlas_cache
        )
        if img is None:
            # ponytail: empty frame — use 1x1 transparent placeholder
            img = Image.new('RGBA', (1, 1), (0, 0, 0, 0))
            ox, oy = 0, 0

        if flip_x:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            # Mirror the offset: content that was on the right is now on the left
            ox = -(ox + img.width)

        # Crop to content bounds while preserving the frame's world-space offset.
        img, ox, oy = crop_to_content_with_offset(img, ox, oy)

        frames.append((img, ox, oy, frame_rate))

    return frames


def build_sprite_sheet(frames_data, char_id, output_dir):
    """Build sprite sheets from rendered frames.

    frames_data: list of (action, direction, is_red, frames) tuples
    """
    os.makedirs(output_dir, exist_ok=True)

    # Clean old sprite sheets to avoid stale files
    for old_file in os.listdir(output_dir):
        if old_file.endswith('.png') or old_file.endswith('.json'):
            os.remove(os.path.join(output_dir, old_file))

    # Group by action
    actions = {}
    for action, direction, is_red, frames in frames_data:
        if action not in actions:
            actions[action] = {}
        team = 'red' if is_red else 'blue'
        if team not in actions[action]:
            actions[action][team] = {}
        actions[action][team][direction] = frames

    meta = {
        'animations': {},
        'sheets': [],
        'char_id': char_id,
    }

    for action, teams in actions.items():
        for team, directions in teams.items():
            # Get all directions sorted
            dirs = sorted(directions.keys())

            # Find max frame dimensions and max frames
            max_frames = 0
            for d in dirs:
                max_frames = max(max_frames, len(directions[d]))

            # Align frames by world coordinates: each frame's (ox, oy) is its
            # top-left in world-pixel space. Find the overall world-pixel bbox
            # across ALL frames, then paste each frame at its world position.
            min_wx = min(ox for d in dirs for _, ox, _, _ in directions[d])
            min_wy = min(oy for d in dirs for _, _, oy, _ in directions[d])
            max_wx = max(ox + img.width for d in dirs for img, ox, _, _ in directions[d])
            max_wy = max(oy + img.height for d in dirs for img, _, oy, _ in directions[d])

            cell_w = max_wx - min_wx + CELL_PADDING * 2
            cell_h = max_wy - min_wy + CELL_PADDING * 2

            sheet_w = cell_w * max_frames
            sheet_h = cell_h * len(dirs)
            sheet = Image.new('RGBA', (sheet_w, sheet_h), (0, 0, 0, 0))

            for di, d in enumerate(dirs):
                frames = directions[d]
                for fi, (img, ox, oy, fr) in enumerate(frames):
                    px = fi * cell_w + CELL_PADDING + (ox - min_wx)
                    py = di * cell_h + CELL_PADDING + (oy - min_wy)
                    sheet.paste(img, (px, py), img)

            sheet_name = f'{char_id}_{action}_{team}.png'
            sheet_path = os.path.join(output_dir, sheet_name)
            sheet.save(sheet_path)
            meta['sheets'].append(sheet_name)

            anim_key = f'{action}_{team}'
            meta['animations'][anim_key] = {
                'action': action,
                'team': team,
                'frames_per_dir': max_frames,
                'num_directions': len(dirs),
                'direction_order': dirs,
                'cell_width': cell_w,
                'cell_height': cell_h,
                'anchor_x': CELL_PADDING - min_wx,
                'anchor_y': CELL_PADDING - min_wy,
                'frame_rate': directions[dirs[0]][0][3] if directions[dirs[0]] else 30,
                'sheet': sheet_name,
            }

    # Save metadata
    meta_path = os.path.join(output_dir, f'{char_id}_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"  Saved {len(meta['sheets'])} sprite sheets to {output_dir}")
    return meta


def safe_anim_name(name):
    """Convert an export name to a stable metadata action key."""
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', name)


def preprocess_exports(asset_id, export_names=None, output_id=None):
    """Pre-render named non-directional exports into pygame sprite sheets.

    This is for effects/projectiles/buildings such as:
      effects: projectile_arrow_basic, fireball_projectile1
      building_tower: StarTower_base_blue, KingTower_blue
      chr_king: King_blue
    """
    print(f"\n{'='*50}")
    print(f"Pre-processing exports: {asset_id}")

    data = load_sc_data(asset_id)
    tex_dir = get_tex_dir(asset_id)
    atlas_cache = {}
    output_id = output_id or asset_id

    exports = data.get('exports', {})
    if export_names is None:
        export_names = sorted(exports.keys())

    out_dir = os.path.join(OUTPUT_DIR, output_id)
    os.makedirs(out_dir, exist_ok=True)
    for old_file in os.listdir(out_dir):
        if old_file.endswith('.png') or old_file.endswith('.json'):
            os.remove(os.path.join(out_dir, old_file))

    meta = {
        'animations': {},
        'sheets': [],
        'char_id': output_id,
        'source_asset': asset_id,
    }

    parent_matrix = {'a': 1.0, 'b': 0.0, 'c': 0.0, 'd': 1.0, 'tx': 0.0, 'ty': 0.0}

    for export_name in export_names:
        if export_name not in exports:
            print(f"  Warning: export not found: {export_name}")
            continue

        clip_id = exports[export_name]
        clip = data.get('movieclips', {}).get(str(clip_id))
        if not clip:
            print(f"  Warning: movieclip not found for {export_name}: {clip_id}")
            continue

        frame_rate = clip.get('frame_rate', 30)
        rendered = []
        for fi in range(max(1, len(clip.get('frames', [])))):
            img, ox, oy = render_movieclip(
                data, tex_dir, clip_id, fi, parent_matrix, None,
                1.0, 1.0, fi, None, atlas_cache
            )
            if img is None:
                img = Image.new('RGBA', (1, 1), (0, 0, 0, 0))
                ox, oy = 0, 0
            img, ox, oy = crop_to_content_with_offset(img, ox, oy)
            rendered.append((img, ox, oy, frame_rate))

        if not rendered:
            continue

        min_wx = min(ox for _, ox, _, _ in rendered)
        min_wy = min(oy for _, _, oy, _ in rendered)
        max_wx = max(ox + img.width for img, ox, _, _ in rendered)
        max_wy = max(oy + img.height for img, _, oy, _ in rendered)

        cell_w = max(1, max_wx - min_wx + CELL_PADDING * 2)
        cell_h = max(1, max_wy - min_wy + CELL_PADDING * 2)
        sheet = Image.new('RGBA', (cell_w * len(rendered), cell_h), (0, 0, 0, 0))

        for fi, (img, ox, oy, _) in enumerate(rendered):
            px = fi * cell_w + CELL_PADDING + (ox - min_wx)
            py = CELL_PADDING + (oy - min_wy)
            sheet.paste(img, (px, py), img)

        action = safe_anim_name(export_name)
        sheet_name = f'{output_id}_{action}.png'
        sheet.save(os.path.join(out_dir, sheet_name))
        meta['sheets'].append(sheet_name)
        meta['animations'][action] = {
            'action': action,
            'export_name': export_name,
            'team': 'neutral',
            'frames_per_dir': len(rendered),
            'num_directions': 1,
            'direction_order': ['0'],
            'cell_width': cell_w,
            'cell_height': cell_h,
            'anchor_x': CELL_PADDING - min_wx,
            'anchor_y': CELL_PADDING - min_wy,
            'frame_rate': frame_rate,
            'sheet': sheet_name,
        }
        print(f"  Rendered {export_name}: {len(rendered)} frames")

    meta_path = os.path.join(out_dir, f'{output_id}_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"  Saved {len(meta['sheets'])} export sheets to {out_dir}")
    return meta


def preprocess_char(char_id, actions=None, directions=None, teams=None):
    """Pre-render a character's animations into sprite sheets."""
    print(f"\n{'='*50}")
    print(f"Pre-processing: {char_id}")

    data = load_sc_data(char_id)
    tex_dir = get_tex_dir(char_id)
    atlas_cache = {}  # Shared cache for atlas textures

    has_tex_dir = os.path.isdir(tex_dir)
    if not has_tex_dir:
        # Check if atlas texture is available as fallback
        textures = data.get('textures', [])
        if not textures:
            print(f"  ERROR: no texture directory or atlas found for {char_id}")
            return None
        print(f"  No _tex directory, extracting from atlas: {textures}")

    # Pixi renders mesh vertices in SC world coordinates and samples atlas UVs.
    # Keep that coordinate system here; pygame can scale the final surfaces if
    # a game wants larger units.
    scale_x, scale_y = 1.0, 1.0
    char_scale = 1.0  # ponytail: use 1.0, container scaling handled by viewer
    print(f"  Render scale: {scale_x:.2f}, {scale_y:.2f}")

    # Determine available actions from exports
    exports = data.get('exports', {})
    available_actions = set()
    for name in exports:
        action, direction, is_red, _ = parse_export_name(name)
        if action and direction is not None:
            available_actions.add(action)

    print(f"  Available actions: {sorted(available_actions)}")

    if actions is None:
        preferred = ['idle', 'run', 'attack']
        actions = [a for a in preferred if a in available_actions]
        actions.extend(a for a in sorted(available_actions) if a not in actions)

    if directions is None:
        directions = ['3', '6', '1', '4', '9', '2', '5', '7', '8']

    if teams is None:
        has_red = any(
            parse_export_name(name)[2] or '_enemy_' in name or '_red_' in name
            for name in exports
        )
        teams = [False, True] if has_red else [False]

    all_frames = []
    for action in actions:
        for is_red in teams:
            action_dirs = []
            for d in directions:
                lookup = FLIP_MIRROR.get(d, d) if d in FLIP_DIRECTIONS else d
                name, _ = get_export_for_action(data, action, lookup, is_red)
                if name is None and d in FLIP_DIRECTIONS:
                    name, _ = get_export_for_action(data, action, d, is_red)
                if name is not None:
                    action_dirs.append(d)

            for d in action_dirs:
                print(f"  Rendering: {action} dir={d} {'red' if is_red else 'blue'}...")
                frames = render_animation(
                    data, tex_dir, action, d, is_red,
                    scale_x, scale_y, char_scale, atlas_cache
                )
                if frames:
                    all_frames.append((action, d, is_red, frames))
                    print(f"    -> {len(frames)} frames")

    # Build sprite sheets
    out_dir = os.path.join(OUTPUT_DIR, char_id)
    meta = build_sprite_sheet(all_frames, char_id, out_dir)
    return meta
