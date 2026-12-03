"""The poster build must refuse to overwrite a hand-edited (or open) rev2 pptx.

Guards the 2026-11-30 incident: Steve's PowerPoint edits to the rev2 pptx were
destroyed by a scripted rebuild. build_poster_rev2.guard_dst() must raise unless
the existing output matches the fingerprint of the last scripted build.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                'cortes2026', 'agu2026_poster'))
import build_poster_rev2 as bp  # noqa: E402


@pytest.fixture
def paths(tmp_path, monkeypatch):
    dst = tmp_path / 'out.pptx'
    monkeypatch.setattr(bp, 'DST', str(dst))
    monkeypatch.setattr(bp, 'FPRINT', str(dst) + '.build-md5')
    monkeypatch.setattr(bp, 'LOCK', str(tmp_path / ('~$' + dst.name)))
    return dst


def _write_fingerprint(dst):
    with open(bp.FPRINT, 'w') as f:
        f.write(bp._md5(str(dst)))


def test_no_output_yet_builds(paths):
    bp.guard_dst()  # nothing to clobber


def test_matching_fingerprint_builds(paths):
    paths.write_bytes(b'scripted build')
    _write_fingerprint(paths)
    bp.guard_dst()


def test_unknown_provenance_refuses(paths):
    paths.write_bytes(b'who wrote this?')
    with pytest.raises(SystemExit, match='unknown provenance'):
        bp.guard_dst()


def test_hand_edit_refuses(paths):
    paths.write_bytes(b'scripted build')
    _write_fingerprint(paths)
    paths.write_bytes(b'scripted build + manual edits in PowerPoint')
    with pytest.raises(SystemExit, match='has been edited'):
        bp.guard_dst()


def test_powerpoint_lock_refuses(paths):
    paths.write_bytes(b'scripted build')
    _write_fingerprint(paths)
    open(bp.LOCK, 'w').close()
    with pytest.raises(SystemExit, match='open in PowerPoint'):
        bp.guard_dst()


def test_force_overrides(paths, capsys):
    paths.write_bytes(b'scripted build + manual edits in PowerPoint')
    bp.guard_dst(force=True)
    assert 'WARNING' in capsys.readouterr().out
