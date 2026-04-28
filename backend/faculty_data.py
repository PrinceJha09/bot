import json
import os

import requests


MAIN_API = "https://admin.nitp.ac.in/api/faculty?type=all"
DETAIL_API = "https://admin.nitp.ac.in/api/faculty?type="
BACKEND_ROOT = os.path.dirname(__file__)
LOCAL_MAIN_FACULTY_FILE = os.path.join(BACKEND_ROOT, "data", "all_faculty.json")
LOCAL_FACULTY_DIR = os.path.join(BACKEND_ROOT, "data")


def _load_local_main_cache():
    if not os.path.exists(LOCAL_MAIN_FACULTY_FILE):
        return []

    try:
        with open(LOCAL_MAIN_FACULTY_FILE, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        return loaded if isinstance(loaded, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _load_main_cache():
    print("Loading main faculty cache...")

    local_data = _load_local_main_cache()
    if local_data:
        return local_data

    try:
        data = requests.get(MAIN_API, timeout=20).json()
    except requests.RequestException:
        data = []

    return data if isinstance(data, list) else []


main_cache = _load_main_cache()
detail_cache = {}


def get_main_cache():
    global main_cache

    if not main_cache:
        main_cache = _load_main_cache()
    return main_cache


def load_local_faculty_detail(email):
    if not email:
        return {}

    local_name = email.split("@")[0].strip()
    if not local_name:
        return {}

    path = os.path.join(LOCAL_FACULTY_DIR, f"{local_name}.json")
    if not os.path.exists(path):
        return {}

    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_detailed(email):
    if email in detail_cache:
        return detail_cache[email]

    local_data = load_local_faculty_detail(email)
    if local_data:
        detail_cache[email] = local_data
        return local_data

    url = DETAIL_API + email
    try:
        data = requests.get(url, timeout=20).json()
    except requests.RequestException:
        data = {}

    detail_cache[email] = data
    return data


def get_main_cache_faculty_by_email(email):
    if not email:
        return None
    return next((faculty for faculty in get_main_cache() if faculty.get("email") == email), None)
