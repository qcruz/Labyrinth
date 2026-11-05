"""
Word Relations Teaching Set Generator

Produces structured token sequences for teaching the WM about
word relationships: synonyms, antonyms, and definitions.

Each relationship expressed in multiple forms to strengthen WM edges:
  ["happy", "synonym", "joyful"]
  ["joyful", "synonym", "happy"]
  ["happy", "means", "joyful"]

  ["hot", "opposite", "cold"]
  ["cold", "opposite", "hot"]
  ["hot", "antonym", "cold"]

  ["ocean", "is", "a", "large", "body", "of", "salt", "water"]
  ["a", "large", "body", "of", "salt", "water", "is", "ocean"]
"""

import random
from typing import Iterator


# ── Synonym pairs ──
SYNONYMS = [
    ("happy", "joyful"), ("sad", "sorrowful"), ("big", "large"),
    ("small", "tiny"), ("fast", "quick"), ("slow", "sluggish"),
    ("smart", "intelligent"), ("dumb", "foolish"), ("brave", "courageous"),
    ("scared", "frightened"), ("angry", "furious"), ("calm", "peaceful"),
    ("beautiful", "gorgeous"), ("ugly", "hideous"), ("rich", "wealthy"),
    ("poor", "destitute"), ("old", "ancient"), ("young", "youthful"),
    ("strong", "powerful"), ("weak", "feeble"), ("hot", "scorching"),
    ("cold", "freezing"), ("bright", "luminous"), ("dark", "shadowy"),
    ("loud", "thunderous"), ("quiet", "silent"), ("hard", "difficult"),
    ("easy", "simple"), ("start", "begin"), ("end", "finish"),
    ("help", "assist"), ("hurt", "injure"), ("love", "adore"),
    ("hate", "despise"), ("build", "construct"), ("destroy", "demolish"),
    ("find", "discover"), ("lose", "misplace"), ("give", "donate"),
    ("take", "seize"), ("push", "shove"), ("pull", "tug"),
    ("rise", "ascend"), ("fall", "descend"), ("teach", "instruct"),
    ("learn", "study"), ("win", "triumph"), ("fail", "flounder"),
    ("run", "sprint"), ("walk", "stroll"),
]

# ── Antonym pairs ──
ANTONYMS = [
    ("happy", "sad"), ("big", "small"), ("fast", "slow"),
    ("hot", "cold"), ("bright", "dark"), ("loud", "quiet"),
    ("hard", "easy"), ("strong", "weak"), ("rich", "poor"),
    ("old", "young"), ("brave", "cowardly"), ("smart", "stupid"),
    ("beautiful", "ugly"), ("love", "hate"), ("start", "end"),
    ("give", "take"), ("push", "pull"), ("rise", "fall"),
    ("teach", "learn"), ("win", "lose"), ("build", "destroy"),
    ("find", "lose"), ("help", "hinder"), ("calm", "agitated"),
    ("deep", "shallow"), ("wide", "narrow"), ("thick", "thin"),
    ("wet", "dry"), ("full", "empty"), ("open", "closed"),
    ("light", "heavy"), ("sharp", "dull"), ("rough", "smooth"),
    ("sweet", "bitter"), ("clean", "dirty"), ("alive", "dead"),
    ("awake", "asleep"), ("true", "false"), ("safe", "dangerous"),
    ("kind", "cruel"), ("honest", "dishonest"), ("visible", "invisible"),
    ("possible", "impossible"), ("legal", "illegal"), ("normal", "abnormal"),
    ("war", "peace"), ("attack", "defend"), ("buy", "sell"),
    ("arrive", "depart"), ("accept", "reject"),
]

# ── Definitions ──
DEFINITIONS = [
    ("a large body of salt water", "ocean"),
    ("frozen water", "ice"),
    ("a device for telling time", "clock"),
    ("the star at the center of our solar system", "sun"),
    ("the natural satellite of earth", "moon"),
    ("a wheeled vehicle powered by an engine", "car"),
    ("a structure where people live", "house"),
    ("a portable device for communication", "phone"),
    ("water falling from clouds", "rain"),
    ("a large plant with trunk and branches", "tree"),
    ("a domesticated animal that barks", "dog"),
    ("a domesticated animal that purrs", "cat"),
    ("the organ that pumps blood", "heart"),
    ("the organ used for thinking", "brain"),
    ("a tool for cutting", "knife"),
    ("a tool for writing", "pen"),
    ("the color of grass", "green"),
    ("the color of the sky on a clear day", "blue"),
    ("a room for preparing food", "kitchen"),
    ("a room for sleeping", "bedroom"),
    ("a person who treats sick people", "doctor"),
    ("a person who teaches students", "teacher"),
    ("the solid surface of the earth", "ground"),
    ("moving air", "wind"),
    ("a large mass of ice and snow", "glacier"),
    ("the study of living organisms", "biology"),
    ("the study of matter and energy", "physics"),
    ("the study of numbers and shapes", "mathematics"),
    ("a group of stars forming a pattern", "constellation"),
    ("a massive burning ball of gas in space", "star"),
    ("the path an object takes around another", "orbit"),
    ("a piece of land surrounded by water", "island"),
    ("a very tall natural formation of rock", "mountain"),
    ("a large flowing body of fresh water", "river"),
    ("the layer of gases surrounding earth", "atmosphere"),
    ("a severe tropical storm with strong winds", "hurricane"),
    ("repeated shaking of the ground", "earthquake"),
    ("a material that conducts electricity well", "metal"),
    ("the force that pulls objects toward earth", "gravity"),
    ("the speed of something in a given direction", "velocity"),
]


def _synonym_sequences() -> list[list[str]]:
    """Generate synonym teaching sequences."""
    seqs = []
    for w1, w2 in SYNONYMS:
        seqs.append([w1, "synonym", w2])
        seqs.append([w2, "synonym", w1])
        seqs.append([w1, "means", w2])
        seqs.append([w2, "means", w1])
        seqs.append([w1, "same_as", w2])
    return seqs


def _antonym_sequences() -> list[list[str]]:
    """Generate antonym teaching sequences."""
    seqs = []
    for w1, w2 in ANTONYMS:
        seqs.append([w1, "opposite", w2])
        seqs.append([w2, "opposite", w1])
        seqs.append([w1, "antonym", w2])
        seqs.append([w2, "antonym", w1])
        seqs.append([w1, "not", w2])
        seqs.append([w2, "not", w1])
    return seqs


def _definition_sequences() -> list[list[str]]:
    """Generate definition teaching sequences."""
    seqs = []
    for defn, word in DEFINITIONS:
        tokens = defn.split()
        seqs.append([word, "is"] + tokens)
        seqs.append(tokens + ["is", word])
        seqs.append([word, "defined_as"] + tokens)
        seqs.append(["definition", "of", word, "is"] + tokens)
    return seqs


def _relational_meta_sequences() -> list[list[str]]:
    """Teach WM that relational terms themselves are synonymous."""
    seqs = []
    # Antonym-family: opposite, not, antonym all mean the same relation
    antonym_terms = ["opposite", "not", "antonym"]
    for i, t1 in enumerate(antonym_terms):
        for t2 in antonym_terms[i+1:]:
            seqs.append([t1, "synonym", t2])
            seqs.append([t2, "synonym", t1])
            seqs.append([t1, "means", t2])
            seqs.append([t2, "means", t1])
            seqs.append([t1, "same_as", t2])
            seqs.append([t2, "same_as", t1])

    # Synonym-family: synonym, means, same_as all mean the same relation
    synonym_terms = ["synonym", "means", "same_as"]
    for i, t1 in enumerate(synonym_terms):
        for t2 in synonym_terms[i+1:]:
            seqs.append([t1, "synonym", t2])
            seqs.append([t2, "synonym", t1])
            seqs.append([t1, "means", t2])
            seqs.append([t2, "means", t1])
            seqs.append([t1, "same_as", t2])
            seqs.append([t2, "same_as", t1])

    # Definition-family: defined_as, is, definition linked
    defn_terms = ["defined_as", "is", "definition"]
    for i, t1 in enumerate(defn_terms):
        for t2 in defn_terms[i+1:]:
            seqs.append([t1, "synonym", t2])
            seqs.append([t2, "synonym", t1])
            seqs.append([t1, "means", t2])
            seqs.append([t2, "means", t1])

    return seqs


# ── Intensity scales (weaker → stronger) ──
INTENSITY_SCALES = [
    ["content", "happy", "joyful", "ecstatic", "euphoric"],
    ["annoyed", "angry", "furious", "enraged", "livid"],
    ["warm", "hot", "scorching", "blazing", "infernal"],
    ["cool", "cold", "freezing", "frigid", "glacial"],
    ["dislike", "hate", "despise", "loathe", "abhor"],
    ["like", "love", "adore", "cherish", "worship"],
    ["tired", "weary", "exhausted", "drained", "spent"],
    ["damp", "wet", "soaked", "drenched", "saturated"],
    ["nervous", "scared", "frightened", "terrified", "petrified"],
    ["good", "great", "excellent", "superb", "magnificent"],
    ["bad", "poor", "terrible", "awful", "catastrophic"],
    ["small", "little", "tiny", "miniature", "microscopic"],
    ["big", "large", "huge", "enormous", "colossal"],
    ["fast", "quick", "rapid", "swift", "lightning"],
]

# ── Part-whole pairs ──
PART_WHOLE = [
    ("wheel", "car"), ("page", "book"), ("leaf", "tree"),
    ("key", "keyboard"), ("pixel", "screen"), ("brick", "wall"),
    ("string", "guitar"), ("petal", "flower"), ("wing", "bird"),
    ("fin", "fish"), ("root", "plant"), ("chapter", "novel"),
    ("verse", "poem"), ("scene", "movie"), ("note", "melody"),
    ("cell", "body"), ("star", "galaxy"), ("island", "archipelago"),
    ("room", "house"), ("branch", "tree"), ("tooth", "mouth"),
    ("finger", "hand"), ("toe", "foot"), ("bone", "skeleton"),
    ("letter", "word"), ("word", "sentence"), ("sentence", "paragraph"),
    ("drop", "ocean"), ("grain", "sand"), ("stitch", "fabric"),
]

# ── Category membership ──
CATEGORIES = {
    "emotion": ["happy", "sad", "angry", "scared", "calm", "love", "hate"],
    "color": ["red", "blue", "green", "yellow", "purple", "orange", "pink",
              "black", "white", "brown"],
    "animal": ["dog", "cat", "bird", "fish", "horse", "snake", "bear",
               "lion", "eagle", "whale"],
    "body_part": ["heart", "brain", "hand", "foot", "eye", "ear", "mouth",
                  "bone", "tooth", "finger"],
    "weather": ["rain", "snow", "wind", "storm", "hurricane", "thunder",
                "lightning", "fog", "hail", "frost"],
    "science": ["biology", "physics", "mathematics", "chemistry", "astronomy",
                "geology", "ecology", "genetics", "botany", "zoology"],
    "tool": ["knife", "pen", "hammer", "saw", "drill", "wrench", "pliers",
             "screwdriver", "chisel", "scissors"],
    "vehicle": ["car", "bus", "train", "plane", "boat", "bicycle",
                "motorcycle", "truck", "helicopter", "submarine"],
    "landform": ["mountain", "river", "island", "valley", "desert", "glacier",
                 "canyon", "plateau", "volcano", "cliff"],
}


def _intensity_sequences() -> list[list[str]]:
    """Generate intensity scale teaching sequences."""
    seqs = []
    for scale in INTENSITY_SCALES:
        # Adjacent pairs as intensity relations
        for i in range(len(scale) - 1):
            seqs.append([scale[i], "intensity", scale[i+1]])
            seqs.append([scale[i+1], "stronger", scale[i]])
            seqs.append([scale[i], "weaker", scale[i+1]])
        # All in same scale are synonyms (related intensity)
        for i in range(len(scale)):
            for j in range(i+1, len(scale)):
                seqs.append([scale[i], "synonym", scale[j]])
    return seqs


def _part_whole_sequences() -> list[list[str]]:
    """Generate part-whole teaching sequences."""
    seqs = []
    for part, whole in PART_WHOLE:
        seqs.append([part, "part_of", whole])
        seqs.append([whole, "has", part])
        seqs.append([part, "is", "part", "of", whole])
    return seqs


def _category_sequences() -> list[list[str]]:
    """Generate category membership teaching sequences."""
    seqs = []
    for cat, members in CATEGORIES.items():
        for m in members:
            seqs.append([m, "is", cat])
            seqs.append([m, "type_of", cat])
        # Members of same category are related
        for i in range(len(members)):
            for j in range(i+1, min(i+3, len(members))):
                seqs.append([members[i], "related", members[j]])
    return seqs


def generate_word_relations_teaching_set(
    include_synonyms: bool = True,
    include_antonyms: bool = True,
    include_definitions: bool = True,
    repetitions: int = 1,
) -> list[list[str]]:
    """Generate comprehensive word relations teaching set."""
    all_seqs = []
    if include_synonyms:
        all_seqs.extend(_synonym_sequences())
    if include_antonyms:
        all_seqs.extend(_antonym_sequences())
    if include_definitions:
        all_seqs.extend(_definition_sequences())
    all_seqs.extend(_relational_meta_sequences())
    all_seqs.extend(_intensity_sequences())
    all_seqs.extend(_part_whole_sequences())
    all_seqs.extend(_category_sequences())

    result = []
    for _ in range(repetitions):
        batch = list(all_seqs)
        random.shuffle(batch)
        result.extend(batch)

    return result
