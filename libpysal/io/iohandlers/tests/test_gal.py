"""Unit tests for gal.py"""

import builtins
import tempfile

import pytest

from .... import examples as pysal_examples
from ....weights import W
from ...fileio import FileIO
from .. import gal
from ..gal import GalIO


def _cp1252_open(*args, **kwargs):
    # open() as on Windows with a cp1252 locale
    if kwargs.get("encoding") is None:
        kwargs["encoding"] = "cp1252"
    return builtins.open(*args, **kwargs)


class TesttestGalIO:
    def setup_method(self):
        self.test_file = test_file = pysal_examples.get_path("sids2.gal")
        self.obj = GalIO(test_file, "r")

    def test___init__(self):
        assert self.obj._typ == str  # noqa: E721

    def test_close(self):
        f = self.obj
        f.close()
        pytest.raises(ValueError, f.read)

    def test_read(self):
        # reading a GAL returns a W
        w = self.obj.read()
        assert w.n == 100
        assert w.sd == pytest.approx(1.5151237573214935)
        assert w.s0 == 462.0
        assert w.s1 == 924.0

    def test_seek(self):
        self.test_read()
        pytest.raises(StopIteration, self.obj.read)
        self.obj.seek(0)
        self.test_read()

    def test_write(self):
        w = self.obj.read()
        with tempfile.NamedTemporaryFile(suffix=".gal") as f:
            fname = f.name
        o = FileIO(fname, "w")
        o.write(w)
        o.close()
        wnew = FileIO(fname, "r").read()
        assert wnew.pct_nonzero == w.pct_nonzero

    def test_utf8(self, monkeypatch, tmp_path):
        # GAL files are UTF-8, also where the locale encoding is not
        monkeypatch.setattr(gal, "open", _cp1252_open, raising=False)
        w = W({"Zürich": ["Αθήνα"], "Αθήνα": ["Zürich"]})
        fname = str(tmp_path / "w.gal")
        o = FileIO(fname, "w")
        o.write(w)
        o.close()
        text = (tmp_path / "w.gal").read_bytes().decode("utf-8")
        assert text.splitlines() == ["2", "Zürich 1", "Αθήνα", "Αθήνα 1", "Zürich"]
        r = FileIO(fname, "r")
        assert r.read().neighbors == w.neighbors
        r.close()
