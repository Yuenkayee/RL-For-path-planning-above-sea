import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from session_pool.client import lease, names_from


def test_exclusive_pool_and_release(tmp_path):
    names = names_from("Heli1, Heli2")
    with lease(names, tmp_path) as first, lease(names, tmp_path) as second:
        assert (first, second) == ("Heli1", "Heli2")
        with pytest.raises(RuntimeError, match="busy"), lease(names, tmp_path):
            pass
    with lease(names, tmp_path) as reused:
        assert reused == first


@pytest.mark.parametrize("names", ["", "Heli1,", "Heli1,Heli1", "../Heli"])
def test_bad_session_names(names):
    with pytest.raises(ValueError):
        names_from(names)
