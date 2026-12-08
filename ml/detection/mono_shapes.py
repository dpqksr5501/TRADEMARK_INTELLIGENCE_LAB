"""Fit overlapping geometric primitives to a single-ink silhouette on a bounded CPU grid."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

GRID = 96
SIZES = (8, 10, 13, 16, 20, 24, 29, 35, 42, 50, 60, 72, 86)
SHAPE_LIMIT = 12


def outline(mask):
    padded = np.pad(mask, 1)
    inside = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return mask & ~inside


def expanded(mask, width):
    return np.asarray(Image.fromarray(mask.astype('uint8')).filter(ImageFilter.MaxFilter(width)), dtype=bool)


def primitive(name, stroke):
    side = 80
    axis = (np.arange(side) + .5) / side * 2 - 1
    x, y = np.meshgrid(axis, axis)
    if name == 'ring':
        radius = x*x + y*y
        shape = (radius <= 1) & (radius >= (1 - stroke)**2)
    elif name == 'cross':
        shape = (abs(x) <= stroke) | (abs(y) <= stroke)
    elif name == 'bars':
        shape = (abs(x) < stroke) | (abs(abs(x) - (1 - stroke)) < stroke)
    elif name == 'diamond':
        shape = abs(x) + abs(y) <= 1
    elif name == 'triangle':
        shape = abs(x) <= (y + 1)/2
    else:
        image = Image.new('L', (side, side))
        vertices = []
        for i in range(10):
            angle = i*pi/5 - pi/2
            radius = .49 * side * (1 if i % 2 == 0 else .42)
            vertices.append((side/2 + radius*cos(angle), side/2 + radius*sin(angle)))
        ImageDraw.Draw(image).polygon(vertices, fill=255)
        return image.crop(image.getbbox())
    return Image.fromarray(shape.astype('uint8') * 255)


@dataclass
class Stencil:
    name: str
    mask: np.ndarray
    edge: np.ndarray
    area: int
    length: int


@lru_cache(maxsize=1)
def stencils():
    bank = []
    definitions = (
        ('triangle', (0,), range(0, 360, 15)), ('diamond', (0,), range(0, 90, 15)),
        ('cross', (.14, .25, .38), range(0, 90, 15)), ('ring', (.13, .23, .46), (0,)),
        ('bars', (.13, .23), range(0, 180, 15)), ('star', (0,), range(0, 72, 12)),
    )
    for name, strokes, angles in definitions:
        for stroke in strokes:
            original = primitive(name, stroke)
            aspects = (.73, 1., 1.24) if name in ('bars', 'ring', 'cross') else (1.,)
            for aspect, angle in product(aspects, angles):
                source = original.resize((original.width, round(original.height * aspect)), Image.Resampling.BILINEAR)
                rotated = source.rotate(angle, Image.Resampling.BICUBIC, expand=True)
                rotated = rotated.crop(rotated.getbbox())
                for side in SIZES:
                    # Size is the longest side of the rotated, tight shape.
                    ratio = side / max(rotated.size)
                    size = tuple(max(1, round(edge * ratio)) for edge in rotated.size)
                    mask = np.asarray(rotated.resize(size, Image.Resampling.BILINEAR)) >= 128
                    contour = outline(mask)
                    area, length = int(mask.sum()), int(contour.sum())
                    if area >= 10 and length:
                        bank.append(Stencil(name, mask, contour, area, length))
    return bank


def foreground(image, *, allow_antialias=False):
    view = image.convert('RGB')
    view.thumbnail((GRID, GRID), Image.Resampling.LANCZOS)
    pixels = np.asarray(view, dtype=np.int16)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    paper = np.median(border, axis=0)
    distance = abs(pixels - paper).max(axis=2)
    contrast = float(np.percentile(distance, 99))
    if contrast < 16 or np.percentile(abs(border - paper).max(axis=1), 75) > 20:
        return None
    mask = distance > max(9, .45 * contrast)
    if not 10 <= mask.sum() < .83 * mask.size:
        return None
    ink = pixels[distance > max(12, .75 * contrast)]
    if len(ink) < 3:
        return None
    ink_color = np.median(ink, axis=0)
    if np.percentile(abs(ink - ink_color).max(axis=1), 85) > 40:
        if not allow_antialias:
            return None
        # Edge pixels from a single ink color lie between that color and the paper.
        axis = ink_color - paper
        magnitude = np.linalg.norm(axis)
        if magnitude == 0:
            return None
        axis /= magnitude
        offsets = ink - paper
        projection = offsets @ axis
        residual = offsets - projection[:, None] * axis
        if (np.percentile(projection, 15) <= 0 or
                np.percentile(abs(residual).max(axis=1), 85) > 12):
            return None
    return mask


def ellipse_fit(mask):
    y, x = np.nonzero(mask)
    points = np.column_stack((x, y))
    center = points.mean(axis=0)
    centered = points - center
    covariance = centered.T @ centered / len(points)
    if np.linalg.det(covariance) < 1:
        return 0., center
    grid = np.indices(mask.shape)[::-1].transpose(1, 2, 0) - center
    # A filled ellipse has inertia equal to its squared radii divided by four.
    estimated = np.einsum('...i,ij,...j->...', grid, np.linalg.inv(covariance), grid) <= 4
    return np.count_nonzero(mask & estimated) / np.count_nonzero(mask | estimated), center


def isolated_ring(mask):
    """Confirm a closed, concentric ring using both observed boundaries."""
    y, x = np.nonzero(mask)
    left, top, right, bottom = int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1
    local = mask[top:bottom, left:right]
    h, w = local.shape
    if min(h, w) < 10 or min(h, w) < .63 * max(h, w):
        return None
    flooded = Image.fromarray(np.pad(local, 1).astype(np.uint8)).copy()
    ImageDraw.floodfill(flooded, (0, 0), 2)
    hole = np.asarray(flooded)[1:-1, 1:-1] == 0
    if not .23 <= hole.mean() <= .68:
        return None
    outer_score, outer_center = ellipse_fit(local | hole)
    inner_score, inner_center = ellipse_fit(hole)
    if (outer_score < .94 or inner_score < .90 or
            np.linalg.norm(outer_center - inner_center) > .06 * min(h, w)):
        return None
    center_x, center_y = map(round, inner_center)
    if not hole[center_y, center_x]:
        return None
    ImageDraw.floodfill(flooded, (center_x + 1, center_y + 1), 3)
    if np.any(np.asarray(flooded) == 0):
        return None
    silhouette = Image.fromarray(local)
    return min(outer_score, inner_score), silhouette, (left, top, right, bottom)


def placements(mask, edge):
    # Circular correlation is only read at valid top-left coordinates; those windows never wrap.
    transform = (GRID, GRID)
    ink = np.where(mask, 1., np.where(expanded(mask, 3), .30, 0.)).astype('float32')
    ink_fft = np.fft.rfft2(ink, s=transform, axes=(0, 1))
    proximity = (.25 * expanded(edge, 5) + .50 * expanded(edge, 3) + .25 * edge).astype('float32')
    edge_fft = np.fft.rfft2(proximity, s=transform, axes=(0, 1))
    h, w = mask.shape
    candidates = []
    ink_area = mask.sum()
    for stencil in stencils():
        sh, sw = stencil.mask.shape
        if sh > h or sw > w or stencil.area > ink_area * 1.2:
            continue
        fill = np.fft.rfft2(stencil.mask.astype('float32'), s=transform, axes=(0, 1)).conj()
        border = np.fft.rfft2(stencil.edge.astype('float32'), s=transform, axes=(0, 1)).conj()
        response = ink_fft * fill * (2.4 / stencil.area) + edge_fft * border / stencil.length
        score = np.fft.irfft2(response, s=transform, axes=(0, 1))[:h-sh+1, :w-sw+1] - 2.4
        for _ in range(5):
            y, x = np.unravel_index(score.argmax(), score.shape)
            quality = float(score[y, x])
            if quality < .40:
                break
            candidates.append((quality, stencil, int(x), int(y)))
            spacing = max(2, min(sh, sw)//4)
            score[max(0,y-spacing):y+spacing+1, max(0,x-spacing):x+spacing+1] = -4
    return candidates


def choose_shapes(candidates, ink, *, contour_aware=False):
    # A short beam compares alternative decompositions of the same foreground.
    # Paying for every primitive discourages filling residual antialiasing with tiny shapes.
    area = int(ink.sum())
    ranked = sorted(candidates, key=lambda c: (c[0] - .33) * c[1].area**.36, reverse=True)
    poses, bins = [], set()
    for score, stencil, x, y in ranked:
        h, w = stencil.mask.shape
        key = (stencil.name, (x+w//2)//3, (y+h//2)//3, max(h,w)//5)
        if key in bins:
            continue
        bins.add(key)
        poses.append((score, stencil, x, y))
        if len(poses) == 360:
            break
    if not poses:
        return []
    target = np.packbits(ink)
    bits = np.empty((len(poses), len(target)), dtype=np.uint8)
    boundaries = np.empty_like(bits) if contour_aware else None
    observed_boundary = expanded(outline(ink), 3) if contour_aware else None
    shape_cost = .075 if contour_aware else .045
    costs = []
    for i, (quality, stencil, x, y) in enumerate(poses):
        layer = np.zeros_like(ink)
        h, w = stencil.mask.shape
        layer[y:y+h, x:x+w] = stencil.mask
        bits[i] = np.packbits(layer)
        if contour_aware:
            layer.fill(False)
            layer[y:y+h, x:x+w] = stencil.edge & observed_boundary[y:y+h, x:x+w]
            boundaries[i] = np.packbits(layer)
        costs.append(max(10, shape_cost * area) + .26 * stencil.area * (1 - quality))
    cost = np.array(costs)
    good = bits & target
    bad = bits & ~target
    penalties = 2.6 * np.bitwise_count(bad).sum(axis=1) + cost if contour_aware else None
    best_value, best = 0., ()
    empty = np.zeros_like(target)
    beam = [(0., (), empty, empty)]
    for _ in range(SHAPE_LIMIT):
        options = {}
        for value, chosen, union, edge_union in beam:
            fresh = np.bitwise_count(good & ~union).sum(axis=1, dtype=np.int32)
            if contour_aware:
                # Visible edges can still support a second object when its fill is shared.
                new_support = np.bitwise_count(boundaries & ~edge_union).sum(axis=1)
                gains = fresh + .8 * new_support - penalties
            else:
                spill = np.bitwise_count(bad & ~union).sum(axis=1, dtype=np.int32)
                gains = fresh - 2.6 * spill - cost
            for index in np.argsort(gains)[-6:]:
                if gains[index] <= 0:
                    continue
                score = value + float(gains[index])
                key = tuple(sorted((*chosen, int(index))))
                if key not in options:
                    added_edges = edge_union | boundaries[index] if contour_aware else edge_union
                    options[key] = (score, key, union | bits[index], added_edges)
                if score > best_value:
                    best_value, best = score, key
        if not options:
            break
        beam = sorted(options.values(), key=lambda state: -state[0])[:6]
    if not best:
        return []
    covered = np.bitwise_or.reduce(good[list(best)])
    if np.bitwise_count(covered).sum() < .76 * area:
        return []
    selected = [poses[i] for i in best]
    quality = sum(q * s.area for q, s, _, _ in selected) / sum(s.area for _, s, _, _ in selected)
    if quality < .64:
        return []
    return selected


@lru_cache(maxsize=512)
def star_landmarks(height, width, packed):
    """Sample the two flanks of each point and the gaps between neighboring arms."""
    shape = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=height*width).reshape(height,width)
    ys, xs = np.nonzero(shape)
    center = np.array([xs.mean(), ys.mean()])
    offsets = np.column_stack([xs,ys]) - center
    radius = np.linalg.norm(offsets, axis=1)
    angles = np.arctan2(offsets[:,1], offsets[:,0])
    phase = np.angle(np.sum(radius**6 * np.exp(5j * angles))) / 5
    tips = []
    for k in range(5):
        direction = phase + k * 2*pi/5
        sector = np.cos(angles-direction) > np.cos(pi/6)
        tips.append(offsets[np.argmax(np.where(sector, radius, -1))])
    tip = np.asarray(tips)
    tangent = np.column_stack([-tip[:,1], tip[:,0]])
    between = (tip + np.roll(tip,-1,axis=0)) / 2
    points = [tip*.74, tip*.90, tip*1.14, tip*.82+tangent*.21,
              tip*.82-tangent*.21, between*.86, between*.43]
    return np.rint(center + np.asarray(points)).astype(int)


def add_supported_stars(selected, candidates, ink):
    # A partly hidden star can have strong local evidence even when the entire scene is rejected.
    ranked = sorted((p for p in candidates if p[1].name == 'star' and
                     min(p[1].mask.shape) >= 12), key=lambda p: p[0]*p[1].area**.18, reverse=True)
    if not ranked:
        return selected
    padded = np.pad(ink, 20, constant_values=False)
    near_ink = np.pad(expanded(ink, 3), 20, constant_values=False)
    explained = np.zeros_like(ink)
    for _, stencil, x, y in selected:
        h, w = stencil.mask.shape
        explained[y:y+h,x:x+w] |= stencil.mask
    supported = []
    for quality, stencil, x, y in ranked[:220]:
        h, w = stencil.mask.shape
        points = star_landmarks(h, w, np.packbits(stencil.mask).tobytes())
        yy, xx = points[:,:,1]+y+20, points[:,:,0]+x+20
        _, _, beyond, left, right, gap, core = padded[yy, xx]
        inside, end = near_ink[yy[:2], xx[:2]]
        arms = inside & end & ~beyond
        tips = int(np.count_nonzero(arms & ~left & ~right))
        gaps = int(np.count_nonzero(~gap & core))
        if tips < 2 or gaps < 2 or quality < .48:
            continue
        evidence = ink[y:y+h,x:x+w] & stencil.mask
        overlap = evidence.sum() / stencil.area
        residual = (evidence & ~explained[y:y+h,x:x+w]).sum() / stencil.area
        if overlap >= .79 and residual >= .20:
            weak_tips = np.count_nonzero(arms & (~left | ~right))
            outside = np.count_nonzero(~left) + np.count_nonzero(~right) + np.count_nonzero(~beyond)
            rank = tips*.65 + weak_tips*.55 + gaps*.5 + 2*(quality+overlap) + outside*.12
            supported.append((rank, (quality, stencil, x, y)))
    result = list(selected)
    for _, pose in sorted(supported, key=lambda item: -item[0]):
        if len(result) >= SHAPE_LIMIT:
            break
        _, stencil, x, y = pose
        h, w = stencil.mask.shape
        duplicate = False
        for _, existing, ex, ey in result:
            eh, ew = existing.mask.shape
            intersection = max(0, min(x+w,ex+ew)-max(x,ex)) * max(0,min(y+h,ey+eh)-max(y,ey))
            if existing.name == 'star' and intersection > .53 * min(h*w,eh*ew):
                duplicate = True
                break
        if not duplicate:
            result.append(pose)
    return result


@lru_cache(maxsize=512)
def outline_samples(height, width, packed):
    """Find the inner and outer boundary along 40 rays in the actual rotated stencil."""
    mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=height*width).reshape(height, width)
    center = np.array([(width-1)/2, (height-1)/2])
    angles = np.arange(40) * (2*pi/40)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    radii = np.arange(0, max(height, width), .4)
    xy = np.rint(center + rays[:, None, :] * radii[None, :, None]).astype(int)
    x, y = xy[..., 0], xy[..., 1]
    valid = (x >= 0) & (y >= 0) & (x < width) & (y < height)
    occupied = valid & mask[y.clip(0, height-1), x.clip(0, width-1)].astype(bool)
    outer = radii[occupied.shape[1]-1-occupied[:, ::-1].argmax(axis=1)]
    inner = radii[occupied.argmax(axis=1)]
    margin = np.maximum(1.6, outer*.14)
    distances = np.stack((outer+margin, (outer+inner)/2, np.maximum(0, inner-margin),
                          np.maximum(0, outer-margin), np.maximum(0, outer-2*margin),
                          outer+np.maximum(1.1, margin*.55)))
    return np.rint(center + rays * distances[..., None]).astype(int)


def add_supported_outlines(selected, candidates, ink):
    """Recover a local ring or diamond if multiple sides have independent boundary evidence."""
    padded = np.pad(ink, 20)
    total = ink.sum()
    near = np.pad(expanded(ink, 3), 20)
    ranked = []
    for label in ('ring', 'diamond'):
        poses = sorted((p for p in candidates if p[1].name == label and min(p[1].mask.shape) >= 13),
                       key=lambda p: p[0]*p[1].area**.25, reverse=True)
        for quality, stencil, x, y in poses[:240]:
            h, w = stencil.mask.shape
            coords = outline_samples(h, w, np.packbits(stencil.mask).tobytes())
            xx, yy = coords[..., 0]+x+20, coords[..., 1]+y+20
            outside, _, hole, inside, core, near_outside = padded[yy, xx]
            if label == 'ring':
                confirmed = ~outside & near[yy[1], xx[1]] & ~hole
                min_points, min_groups = 21, 3
            else:
                confirmed = ~outside & inside & core
                min_points, min_groups = 26, 4
            support = int(confirmed.sum())
            groups = int(np.count_nonzero(confirmed.reshape(4, 10).sum(axis=1) >= 3))
            local = ink[y:y+h, x:x+w]
            covered = (local & stencil.mask).sum()
            fill = covered / stencil.area
            if support < min_points or np.count_nonzero(confirmed & ~near_outside) < min_points-4:
                continue
            # When a pose encloses nearly all of an unknown icon, require its actual silhouette to fit.
            if total-local.sum() < .22*total and covered/(total+stencil.area-covered) < .80:
                continue
            if groups >= min_groups and fill >= .80:
                ranked.append((support/40 + .6*quality + .4*fill, (quality, stencil, x, y)))
    result = list(selected)
    explained = np.zeros_like(ink)
    for _, stencil, x, y in result:
        h, w = stencil.mask.shape
        explained[y:y+h,x:x+w] |= stencil.mask
    for _, pose in sorted(ranked, key=lambda item: -item[0]):
        if len(result) >= SHAPE_LIMIT:
            break
        _, stencil, x, y = pose
        h, w = stencil.mask.shape
        occupied = explained[y:y+h,x:x+w]
        if (stencil.mask & ink[y:y+h,x:x+w] & ~occupied).sum() < .30*stencil.area:
            continue
        duplicates = False
        for _, other, ox, oy in result:
            oh, ow = other.mask.shape
            intersection = max(0, min(x+w, ox+ow)-max(x, ox)) * max(0, min(y+h, oy+oh)-max(y, oy))
            if other.name == stencil.name and intersection > .55*min(w*h, ow*oh):
                duplicates = True
                break
        if not duplicates:
            result.append(pose)
            occupied |= stencil.mask
    return result


def _select_shapes(candidates, mask, recover_stars, recover_outlines, contour_aware):
    selected = choose_shapes(candidates, mask, contour_aware=contour_aware)
    if recover_stars:
        selected = add_supported_stars(selected, candidates, mask)
    if recover_outlines:
        selected = add_supported_outlines(selected, candidates, mask)
    return selected


def fit_shapes(image, *, recover_stars=True, recover_outlines=True, contour_aware=True):
    mask = foreground(image)
    if recover_outlines:
        ring_mask = mask if mask is not None else foreground(image, allow_antialias=True)
        ring = isolated_ring(ring_mask) if ring_mask is not None else None
        if ring is not None:
            score, silhouette, (x, y, right, bottom) = ring
            sx, sy = image.width / ring_mask.shape[1], image.height / ring_mask.shape[0]
            return [dict(label='ring', box=[round(x*sx), round(y*sy), round(right*sx), round(bottom*sy)],
                         fit=round(score, 3), silhouette=silhouette)]
    if mask is None:
        return []
    candidates = placements(mask, outline(mask))
    selected = _select_shapes(candidates, mask, recover_stars, recover_outlines, contour_aware)
    if contour_aware and not selected:
        selected = _select_shapes(candidates, mask, recover_stars, recover_outlines, False)
    output = []
    for quality, stencil, x, y in selected:
        h, w = stencil.mask.shape
        box = [round(x*image.width/mask.shape[1]), round(y*image.height/mask.shape[0]),
               round((x+w)*image.width/mask.shape[1]), round((y+h)*image.height/mask.shape[0])]
        output.append(dict(label=stencil.name, box=box, fit=round(min(1., quality), 3),
                           silhouette=Image.fromarray(stencil.mask)))
    return output
