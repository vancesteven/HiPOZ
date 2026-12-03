#!/usr/bin/env python3
"""
Swap picture payloads in a pptx IN PLACE, by shape name, changing nothing else.

    python swap_poster_images.py <pptx> "<shape_name>=<image.png>" [...]

For each pair, the picture shape with that name on slide 1 keeps its position,
size and every other property; only the bytes of its image part are replaced
(the part must not be shared with another shape). Refuses to run if the pptx
has an open PowerPoint lock file (~$ prefix). After saving, the file is
re-opened and each swapped shape's left/top/width/height are checked against
the pre-swap values; a mismatch raises.
"""
import os
import sys

from pptx import Presentation

EMU_IN = 914400.0


def _picture_by_name(prs, name):
    matches = [sh for sh in prs.slides[0].shapes if sh.name == name]
    if not matches:
        raise SystemExit(f'no shape named {name!r} on slide 1')
    if len(matches) > 1:
        raise SystemExit(f'{len(matches)} shapes named {name!r} on slide 1')
    return matches[0]


def _image_part(shape):
    rid = shape._element.blipFill.blip.rEmbed
    return shape.part.related_part(rid)


def swap_images(pptx_path, pairs):
    """pairs: list of (shape_name, image_path). Saves pptx in place."""
    lock = os.path.join(os.path.dirname(os.path.abspath(pptx_path)) or '.',
                        '~$' + os.path.basename(pptx_path))
    if os.path.exists(lock):
        raise SystemExit(f'{pptx_path} appears open in PowerPoint '
                         f'(lock file {lock}); close it first')

    prs = Presentation(pptx_path)

    # Map every picture to its image part, to detect shared parts.
    part_users = {}
    for sh in prs.slides[0].shapes:
        if sh.shape_type == 13:   # PICTURE
            part_users.setdefault(_image_part(sh).partname, []).append(sh.name)

    geom = {}
    for name, img in pairs:
        sh = _picture_by_name(prs, name)
        part = _image_part(sh)
        users = part_users.get(part.partname, [])
        if len(users) > 1:
            raise SystemExit(f'image part {part.partname} of {name!r} is shared '
                             f'by {users}; blob swap would change them all')
        with open(img, 'rb') as f:
            blob = f.read()
        if blob[:8] != b'\x89PNG\r\n\x1a\n':
            raise SystemExit(f'{img} is not a PNG; part {part.partname} is '
                             f'{part.content_type}')
        part._blob = blob
        geom[name] = (sh.left, sh.top, sh.width, sh.height)
        print(f'{name}: {part.partname} <- {img} ({len(blob)} bytes), kept '
              f'{sh.width / EMU_IN:.3f} x {sh.height / EMU_IN:.3f} in at '
              f'({sh.left / EMU_IN:.3f}, {sh.top / EMU_IN:.3f}) in')

    prs.save(pptx_path)

    # Verify geometry and payloads survived the round trip.
    chk = Presentation(pptx_path)
    for name, img in pairs:
        sh = _picture_by_name(chk, name)
        if (sh.left, sh.top, sh.width, sh.height) != geom[name]:
            raise SystemExit(f'{name}: geometry changed after save!')
        with open(img, 'rb') as f:
            if _image_part(sh).blob != f.read():
                raise SystemExit(f'{name}: saved image bytes differ from {img}')
    print(f'saved {pptx_path}; geometry and payloads verified')


def main(argv):
    if len(argv) < 3 or any('=' not in a for a in argv[2:]):
        raise SystemExit(__doc__)
    pairs = [tuple(a.split('=', 1)) for a in argv[2:]]
    swap_images(argv[1], pairs)


if __name__ == '__main__':
    main(sys.argv)
