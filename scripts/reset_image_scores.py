"""One-time migration for the TextProd image pilot, between trainer blocks."""
import fcntl
import json
from scripts.db_checkpoint import ROOT, atomic_write, snapshot


def reset(data, pilot):
    ids = {q["id"] for q in pilot["questions"]}
    rows = [q for q in data["questions"] if q["id"] in ids]
    if (pilot["split"] != "train" or len(ids) != 140 or len(rows) != len(ids)
            or {q["id"] for q in rows if "image" in q} != ids):
        raise ValueError("Image pilot IDs do not match the live pool")
    stats = data["stats"]
    if stats.get("image_scoring") in ("exact_prefix_v1", "exact_label_v2"):
        return None
    attempts = sum(q["attempts"] for q in rows)
    hits = sum(q["correct_count"] for q in rows)
    if stats["total_attempts"] < attempts:
        raise ValueError("Inconsistent database attempt total")
    for q in rows:
        q.pop("recent_results", None)
        q.pop("retry_start_attempts", None)
        for key in ("attempts", "correct_count", "last_used"):
            if key in q:
                q[key] = 0
    stats["total_attempts"] -= attempts
    stats.pop("last_rotation", None)
    stats["image_scoring"] = "exact_prefix_v1"
    return attempts, hits


def migrate():
    path = ROOT/"data/textprod_db.json"
    original = path.read_bytes()
    data = json.loads(original)
    pilot = json.loads((ROOT/"data/vision/pilot.json").read_bytes())
    result = reset(data, pilot)
    if result is None:
        print("Already migrated")
        return
    saved = snapshot("textprod",original,"before_image_prefix")
    if path.read_bytes() != original:
        raise RuntimeError("Concurrent database update")
    atomic_write(path,json.dumps(data).encode())
    if json.loads(path.read_bytes()) != data:
        raise RuntimeError("Image reset verification failed")
    print("Verified",saved,"prior attempts and hits",result,"epoch",
          json.loads((ROOT/"checkpoints/training_history.json").read_bytes())[-1]["epoch"])


if __name__ == "__main__":
    with (ROOT/"checkpoints/.trainer.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        migrate()
