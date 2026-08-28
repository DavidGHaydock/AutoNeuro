"""Backend-agnostic decision record."""
import json
import os
import pickle


def save_decision_record(record: dict, folder: str, block_id: int) -> str:
    """Write a backend-agnostic decision record (schema in search_module._make_record). Backend internals live
    in the nested 'backend' key, never in the core record. Returns the JSON path."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"decision_block{block_id}.json")
    with open(path, "w") as f:
        json.dump(record, f, indent=2, default=_default)
    return path


def _default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def save_backend_object(obj, folder: str, block_id: int) -> str:
    """Optional: persist the fitted backend object separately (never inside the record)."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"decision_block{block_id}_backend.pkl")
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return path
