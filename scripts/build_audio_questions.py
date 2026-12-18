"""Create deterministic synthetic audio examples. No microphone or network."""
import json
import hashlib
from pathlib import Path
import numpy as np
from src.tools.audio_gen import encode, wav, RATE, SLICE
from src.utils.run_io import atomic_output

TASKS = {
    "pitch": {"low": [240]*8, "high": [1800]*8},
    "direction": {"rising": [250,400,600,880,1280,1800,2500,3000],
                  "falling": [3000,2500,1800,1280,880,600,400,250]},
    "rhythm": {"steady": [600]*8, "pulsed": [600,0]*4,
               "paired": [600,600,0,0]*2},
    "pattern": {"alternating": [400,1280]*4, "grouped": [400,400,1280,1280]*2,
                "ascending": [240,400,880,1280]*2, "descending": [1280,880,400,240]*2},
}


def build():
    outputs = {}
    seen = set()
    for split in ("train","test"):
        rows = []
        for level,(task,classes) in enumerate(TASKS.items(),1):
            for label,notes in classes.items():
                for j in range(5):
                    # Match loudness across classes and vary pitch within its band.
                    gain = (0.18 if split=="train" else 0.22) + .09*j
                    scale = (0.94 if split=="train" else 1.02) + j*.01
                    t = np.arange(SLICE)/RATE
                    envelope = np.minimum(1,np.minimum(t,.125-t)*200)
                    samples = np.concatenate([gain*envelope*np.sin(2*np.pi*f*scale*t) for f in notes])
                    audio = encode(wav(samples))
                    if audio in seen:
                        raise ValueError("Duplicate encoded frame")
                    seen.add(audio)
                    uid = hashlib.sha256(audio).hexdigest()[:16]
                    rows.append(dict(id="audio_v1_"+uid, source="tones_"+split,
                        q_type="audio_"+task, audio_level=level,audio=list(audio),
                        context_tokens=["Sound",task,"="],answer=label,difficulty_tier=level,
                        attempts=0,correct_count=0,retired=False,distractors=[]))
        outputs[split] = rows
    return outputs


if __name__ == "__main__":
    for split,rows in build().items():
        path = Path("data/audio/pilot.json" if split=="train" else "data/benchmarks/audio_v1.json")
        with atomic_output(path) as stream:
            json.dump(dict(split=split,questions=rows),stream)
        print(path,len(rows))
