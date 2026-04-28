import json
import os
from functools import lru_cache


BACKEND_ROOT = os.path.dirname(__file__)
CONFIG_DIR = os.path.join(BACKEND_ROOT, "config")


@lru_cache(maxsize=None)
def load_json_config(name):
    path = os.path.join(CONFIG_DIR, name)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
