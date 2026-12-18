"""Deterministic TextProd recognition and synthesis exercises."""
import hashlib
import json
import random
from pathlib import Path

from src.tools import audio_gen, image_gen
from src.utils.run_io import atomic_output
from src.world_model.shutter import label


def build():
    rng = random.Random(104)
    rows, seen = [], set()

    def add(kind, task, level, prompt, answer, data, generate=False):
        frame = bytes(data)
        key = (kind, generate, frame)
        if key in seen:
            raise ValueError((task, frame))
        seen.add(key)
        uid = hashlib.sha256(task.encode() + frame).hexdigest()[:16]
        row = dict(id=f"media_v2_{uid}", source="media_v2_train",
                   q_type=f"{kind}_{task}", context_tokens=prompt,
                   answer=answer, difficulty_tier=level, attempts=0,
                   correct_count=0, retired=False, distractors=[])
        row[kind+"_level"] = level
        if generate:
            row.update(generate=kind, media_target=list(frame))
        else:
            row[kind] = list(frame)
        rows.append(row)

    # Equal-size objects and balanced labels prevent counting lit pixels
    # or measuring total energy from solving the location tasks.
    for i in range(12):
        for side in range(4):
            x, y = i % 3 + 4*(side % 2), (i//3)%3 + 4*(side//2)
            frame = [0]*8
            size = 2 if i < 9 else 1
            for j in range(size):
                frame[y+j] = (192 if size == 2 else 128) >> x
            add("image", "location", 2, "Image square location =".split(),
                ["top left","top right","bottom left","bottom right"][side], frame)
        for relation in ("above", "below"):
            frame = [0]*8
            a,b = (i%3, 4+i//3)
            if relation == "below":
                a,b = b,a
            frame[a],frame[b] = 240 >> (i%5), 128 >> (i%8)
            add("image","relation",3,"Image bar relative to dot =".split(),relation,frame)
        for relation in ("same","different"):
            a,b = rng.sample(range(1,256),2)
            top = [a,b,0,0]
            bottom = top if relation == "same" else [b,a,0,0]
            add("image","halves",4,"Image compare upper and lower halves =".split(),
                relation,top+bottom)
        for task,variants in [
            ("peak",{"early":[2,6,3,2,2,3,4,2],"late":[2,4,3,2,2,3,6,2]}),
            ("contour",{"valley":[5,4,3,2,2,3,4,5],"hill":[2,3,4,5,5,4,3,2]}),
            ("repeat",{"same":[2,4,3,5]*2,"different":[2,4,3,5,2,3,4,5]})]:
            for name,notes in variants.items():
                levels = bytearray(64)
                for t,note in enumerate(notes):
                    levels[8*t + note + i%3-1] = 95+10*i
                prompt = dict(peak="Sound highest note timing",contour="Sound pitch shape",
                              repeat="Sound compare first and last four notes")[task]
                add("audio",task,3,(prompt+" =").split(),name,levels)
        for count in (2,3,4):
            levels = bytearray(64)
            for t in range(count):
                levels[8*(2*t+i%2)+i%6+1] = 80+i*9
            add("audio","count",2,"Sound count beats =".split(),str(count),levels)

    for kind,tool in (("image",image_gen),("audio",audio_gen)):
        def exercise(task, level, instruction, draft):
            output = tool.generate(draft)
            frame = output[0] if kind == "image" else tool.encode(output)
            add(kind,"generate_"+task,level,[kind+"Gen",*instruction,"submit"],
                "PNG" if kind == "image" else "WAV",frame,True)
        for i,c in enumerate(map(chr, range(34,125,6))):
            pair = [c, chr(122-6*i)]
            exercise("copy",1,["copy",c],[c])
            exercise("repeat",2,["repeat",*pair,"twice"],pair*2)
            exercise("reverse",3,["reverse",*pair],pair[::-1])
        for i in range(8):
            if kind == "image":
                exercise("line",4,["white","column",str(i+1),"from","left"],[label(bytes([128>>i]))]*8)
                exercise("line",4,["white","row",str(i+1),"from","top"],
                         [label(bytes([0]))]*i+[label(bytes([255]))])
                continue
            for length in (2,4):
                note = bytes(255 if j == i else 0 for j in range(8))
                exercise("tone",4,["full","band",str(i+1),"from","low","for",str(length),"slices"],
                         [label(bytes([b])) for b in note*length])
    return rows


if __name__ == "__main__":
    rows = build()
    with atomic_output(Path("data/media_v2.json")) as stream:
        json.dump(dict(split="train",questions=rows),stream)
    print(len(rows))
