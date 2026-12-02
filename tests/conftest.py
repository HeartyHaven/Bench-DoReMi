import os, sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["DOREMI_OFFLINE"] = "1"          # tests never download


def _data():
    from doremi import paths
    return paths.data_root()


def have_task(task):
    return os.path.isdir(os.path.join(_data(), "tasks", task))


needs_data = pytest.mark.skipif(not os.path.exists(os.path.join(_data(), "tasks.json")), reason="benchmark data not downloaded (python -m doremi download)")
