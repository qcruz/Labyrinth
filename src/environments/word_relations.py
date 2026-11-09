"""
WordRelations — Semantic relationship reasoning via control tokens.

Tests whether the model can discriminate and reason about semantic relationships:
  - Synonym: "happy" → pick "joyful"
  - Antonym: "hot" opposite → pick "cold"
  - Definition: "a large body of salt water" → pick "ocean"
  - Analogy: "happy is to joyful as sad is to ?" → pick "sorrowful"
  - Two-hop chain: "synonym of opposite of happy ?" → pick "sorrowful"
  - Odd-one-out: 4 synonyms + 1 unrelated → pick the outlier
  - Relationship ID: "happy joyful" → pick "synonym"

D1: Synonyms only
D2: + Antonyms
D3: + Definitions
D4: + Analogies (pattern matching across pairs)
D5: + Two-hop chains (multi-step relational reasoning)
D6: + Odd-one-out (group membership detection)
D7: + Relationship identification (meta-relational reasoning)
D8: + Homonym disambiguation (multiple meanings of same word)
D9: + Homophone disambiguation (sound-alike words with different meanings)
D10: + Context-dependent meaning (sentence uses homonym/homophone, pick correct
      definition from context). Crossover with GenTrain/ReadComp.

Actions: Control tokens only. Content selection via optionState.
"""

import random
import torch
from .control_env import ControlEnv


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
    ["uneasy", "worried", "anxious", "panicked", "hysteric"],
    ["good", "great", "excellent", "superb", "magnificent"],
    ["bad", "poor", "terrible", "awful", "catastrophic"],
    ["small", "little", "tiny", "miniature", "microscopic"],
    ["big", "large", "huge", "enormous", "colossal"],
    ["fast", "quick", "rapid", "swift", "lightning"],
    ["slow", "sluggish", "crawling", "glacial", "frozen"],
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
    "building": ["house", "school", "hospital", "church", "castle", "tower",
                 "bridge", "factory", "library", "museum"],
    "tool": ["knife", "pen", "hammer", "saw", "drill", "wrench", "pliers",
             "screwdriver", "chisel", "scissors"],
    "vehicle": ["car", "bus", "train", "plane", "boat", "bicycle",
                "motorcycle", "truck", "helicopter", "submarine"],
    "landform": ["mountain", "river", "island", "valley", "desert", "glacier",
                 "canyon", "plateau", "volcano", "cliff"],
}

# ── Homonyms (words with multiple meanings) ──
HOMONYMS = [
    ("bank", ["river edge", "financial institution", "to rely on"]),
    ("bat", ["flying mammal", "sports equipment", "to swing"]),
    ("bark", ["tree covering", "dog sound", "sailing vessel"]),
    ("crane", ["large bird", "lifting machine", "to stretch neck"]),
    ("date", ["calendar day", "romantic outing", "palm fruit"]),
    ("fair", ["just", "carnival", "light complexion"]),
    ("fly", ["winged insect", "to travel by air", "zipper flap"]),
    ("jam", ["fruit preserve", "traffic congestion", "to squeeze"]),
    ("light", ["illumination", "not heavy", "to ignite"]),
    ("match", ["fire starter", "competition", "to correspond"]),
    ("mine", ["belonging to me", "underground excavation", "explosive device"]),
    ("nail", ["finger covering", "metal fastener", "to succeed perfectly"]),
    ("palm", ["hand center", "tropical tree", "to conceal"]),
    ("park", ["green space", "to leave a vehicle", "amusement area"]),
    ("pitch", ["musical tone", "to throw", "dark substance", "sales talk"]),
    ("play", ["theatrical performance", "to participate in game", "to perform music"]),
    ("point", ["sharp tip", "score unit", "to indicate direction"]),
    ("ring", ["jewelry", "telephone sound", "boxing area"]),
    ("rock", ["stone", "music genre", "to sway"]),
    ("rose", ["flower", "past tense of rise", "pinkish color"]),
    ("run", ["to move quickly", "a tear in fabric", "to operate"]),
    ("seal", ["marine mammal", "to close tightly", "official stamp"]),
    ("spring", ["season", "water source", "coiled metal", "to jump"]),
    ("star", ["celestial body", "famous person", "shape symbol"]),
    ("stick", ["wooden branch", "to adhere", "to poke"]),
    ("tear", ["eye drop", "to rip", "a rip"]),
    ("tire", ["rubber wheel covering", "to become fatigued"]),
    ("trunk", ["tree stem", "elephant nose", "storage chest", "car compartment"]),
    ("wave", ["ocean movement", "hand gesture", "physics phenomenon"]),
    ("well", ["water source", "in good health", "satisfactorily"]),
]

# ── Homophones (different words that sound alike) ──
HOMOPHONES = [
    ("their", "there", "they're"),
    ("to", "too", "two"),
    ("write", "right", "rite"),
    ("bear", "bare"),
    ("flour", "flower"),
    ("night", "knight"),
    ("pair", "pear", "pare"),
    ("sea", "see"),
    ("sun", "son"),
    ("know", "no"),
    ("hear", "here"),
    ("wood", "would"),
    ("week", "weak"),
    ("peace", "piece"),
    ("wait", "weight"),
    ("break", "brake"),
    ("mail", "male"),
    ("tail", "tale"),
    ("sail", "sale"),
    ("steal", "steel"),
    ("meet", "meat"),
    ("reed", "read"),
    ("dear", "deer"),
    ("blew", "blue"),
    ("ate", "eight"),
    ("one", "won"),
    ("hour", "our"),
    ("die", "dye"),
    ("buy", "by", "bye"),
    ("cell", "sell"),
    ("hole", "whole"),
    ("made", "maid"),
    ("rain", "reign", "rein"),
    ("tied", "tide"),
    ("waste", "waist"),
    ("wear", "where"),
    ("witch", "which"),
    ("feat", "feet"),
    ("grown", "groan"),
    ("plain", "plane"),
]

# Definitions for homophone disambiguation
HOMOPHONE_DEFS = {
    "their": "belonging to them", "there": "in that place", "they're": "they are",
    "to": "toward", "too": "also or excessive", "two": "the number 2",
    "write": "to put words on paper", "right": "correct or opposite of left", "rite": "a ceremony",
    "bear": "large mammal", "bare": "uncovered",
    "flour": "ground grain for baking", "flower": "plant blossom",
    "night": "after sunset", "knight": "armored warrior",
    "pair": "a set of two", "pear": "a fruit", "pare": "to peel",
    "sea": "large body of salt water", "see": "to perceive with eyes",
    "sun": "the star in our sky", "son": "male child",
    "know": "to understand", "no": "negative response",
    "hear": "to perceive sound", "here": "in this place",
    "wood": "material from trees", "would": "past tense of will",
    "week": "seven days", "weak": "lacking strength",
    "peace": "absence of conflict", "piece": "a part of something",
    "wait": "to stay in place", "weight": "heaviness",
    "break": "to shatter", "brake": "device to stop motion",
    "mail": "postal delivery", "male": "masculine gender",
    "tail": "animal appendage", "tale": "a story",
    "sail": "wind-catching cloth on boat", "sale": "selling at reduced price",
    "steal": "to take without permission", "steel": "strong metal alloy",
    "meet": "to encounter", "meat": "animal flesh as food",
    "reed": "tall grass plant", "read": "past tense of read",
    "dear": "beloved or expensive", "deer": "antlered animal",
    "blew": "past tense of blow", "blue": "a color",
    "ate": "past tense of eat", "eight": "the number 8",
    "one": "the number 1", "won": "past tense of win",
    "hour": "sixty minutes", "our": "belonging to us",
    "die": "to cease living", "dye": "to color with pigment",
    "buy": "to purchase", "by": "near or beside", "bye": "farewell",
    "cell": "basic unit of life", "sell": "to exchange for money",
    "hole": "an opening", "whole": "entire or complete",
    "made": "past tense of make", "maid": "household servant",
    "rain": "water from clouds", "reign": "period of rule", "rein": "strap to control horse",
    "tied": "fastened with knot", "tide": "ocean water movement",
    "waste": "to use carelessly", "waist": "middle of body",
    "wear": "to have clothing on", "where": "at what place",
    "witch": "person practicing magic", "which": "what one of several",
    "feat": "remarkable achievement", "feet": "plural of foot",
    "grown": "past participle of grow", "groan": "a deep sound of pain",
    "plain": "simple or flat land", "plane": "aircraft or flat surface",
}

# Distractor pool — common words for wrong options
DISTRACTOR_POOL = list(set(
    [w for pair in SYNONYMS for w in pair]
    + [w for pair in ANTONYMS for w in pair]
    + [d for _, d in DEFINITIONS]
    + [w for scale in INTENSITY_SCALES for w in scale]
    + [w for pair in PART_WHOLE for w in pair]
    + [w for members in CATEGORIES.values() for w in members]
    + ["table", "window", "paper", "stone", "water", "fire", "earth",
       "air", "food", "music", "color", "shape", "number", "letter",
       "animal", "plant", "metal", "glass", "wood", "cloth"]
))

# Build lookup dicts for chain reasoning
_SYN_MAP: dict[str, list[str]] = {}
for _w1, _w2 in SYNONYMS:
    _SYN_MAP.setdefault(_w1, []).append(_w2)
    _SYN_MAP.setdefault(_w2, []).append(_w1)

_ANT_MAP: dict[str, list[str]] = {}
for _w1, _w2 in ANTONYMS:
    _ANT_MAP.setdefault(_w1, []).append(_w2)
    _ANT_MAP.setdefault(_w2, []).append(_w1)


class WordRelationsEnv(ControlEnv):
    """
    Semantic relationship reasoning across 7 difficulty levels.

    D1: synonyms only
    D2: + antonyms
    D3: + definitions
    D4: + analogies
    D5: + two-hop chains
    D6: + odd-one-out
    D7: + relationship identification
    D8: + homonym disambiguation
    D9: + homophone disambiguation
    D10: + context-dependent meaning
    """

    def __init__(self, difficulty: int = 1, max_rounds: int = 50,
                 max_steps_per_round: int = 4):
        super().__init__(max_steps=max_rounds * max_steps_per_round)
        self.difficulty = max(1, min(10, difficulty))
        self.max_rounds = max_rounds

        self._answer_options: list[str] = []
        self._answer_correct_idx: int = 0

        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0

    def _on_reset(self):
        self.round_num = 0
        self.correct_count = 0
        self.total_count = 0
        self._new_question()

    def _new_question(self):
        question_types = ["synonym"]
        if self.difficulty >= 2:
            question_types.append("antonym")
        if self.difficulty >= 3:
            question_types.append("definition")
        if self.difficulty >= 4:
            question_types.append("analogy")
        if self.difficulty >= 5:
            question_types.append("chain")
        if self.difficulty >= 6:
            question_types.append("odd_one_out")
        if self.difficulty >= 7:
            question_types.append("relation_id")
        if self.difficulty >= 8:
            question_types.append("homonym")
        if self.difficulty >= 9:
            question_types.append("homophone")
        if self.difficulty >= 10:
            question_types.append("context_meaning")

        qtype = random.choice(question_types)

        if qtype == "synonym":
            self._make_synonym_question()
        elif qtype == "antonym":
            self._make_antonym_question()
        elif qtype == "definition":
            self._make_definition_question()
        elif qtype == "analogy":
            self._make_analogy_question()
        elif qtype == "chain":
            self._make_chain_question()
        elif qtype == "odd_one_out":
            self._make_odd_one_out_question()
        elif qtype == "relation_id":
            self._make_relation_id_question()
        elif qtype == "homonym":
            self._make_homonym_question()
        elif qtype == "homophone":
            self._make_homophone_question()
        elif qtype == "context_meaning":
            self._make_context_meaning_question()

    def _make_synonym_question(self):
        word, answer = random.choice(SYNONYMS)
        if random.random() < 0.5:
            word, answer = answer, word
        self.context_tokens = ["synonym", "of", word, "?"]
        self.working_buffer = ["synonym", word]
        self._build_options(answer, qtype="synonym", query_word=word)

    def _make_antonym_question(self):
        word, answer = random.choice(ANTONYMS)
        if random.random() < 0.5:
            word, answer = answer, word
        self.context_tokens = ["opposite", "of", word, "?"]
        self.working_buffer = ["opposite", word]
        self._build_options(answer, qtype="antonym", query_word=word)

    def _make_definition_question(self):
        definition, answer = random.choice(DEFINITIONS)
        def_tokens = definition.split()
        self.context_tokens = def_tokens + ["?"]
        self.working_buffer = list(def_tokens)
        self._build_options(answer, qtype="definition")

    def _make_analogy_question(self):
        """A is to B as C is to ? — uses same relation type across two pairs."""
        rel_type = random.choice(["synonym", "antonym"])
        pairs = SYNONYMS if rel_type == "synonym" else ANTONYMS
        # Pick two different pairs
        p1, p2 = random.sample(pairs, 2)
        a, b = p1
        c, answer = p2
        # Randomly swap direction within pairs
        if random.random() < 0.5:
            a, b = b, a
        if random.random() < 0.5:
            c, answer = answer, c

        self.context_tokens = [a, "is", "to", b, "as", c, "is", "to", "?"]
        self.working_buffer = [a, b, c, rel_type]
        self._build_options(answer, qtype="analogy", query_word=c)

    def _make_chain_question(self):
        """Two-hop reasoning: synonym of opposite, opposite of synonym, etc."""
        chain_type = random.choice([
            "synonym_of_opposite",
            "opposite_of_synonym",
            "synonym_of_synonym",
            "opposite_of_opposite",
        ])

        # Try to find a valid chain (some words may not have both relations)
        for _ in range(20):
            if chain_type == "synonym_of_opposite":
                # Pick word with antonym, then find synonym of that antonym
                word = random.choice([w for w in _ANT_MAP if _ANT_MAP[w]])
                mid = random.choice(_ANT_MAP[word])
                if mid in _SYN_MAP and _SYN_MAP[mid]:
                    answer = random.choice(_SYN_MAP[mid])
                    self.context_tokens = ["synonym", "of", "opposite",
                                           "of", word, "?"]
                    self.working_buffer = ["synonym", "opposite", word]
                    self._build_options(answer, qtype="chain",
                                        query_word=word, exclude=[mid])
                    return

            elif chain_type == "opposite_of_synonym":
                word = random.choice([w for w in _SYN_MAP if _SYN_MAP[w]])
                mid = random.choice(_SYN_MAP[word])
                if mid in _ANT_MAP and _ANT_MAP[mid]:
                    answer = random.choice(_ANT_MAP[mid])
                    self.context_tokens = ["opposite", "of", "synonym",
                                           "of", word, "?"]
                    self.working_buffer = ["opposite", "synonym", word]
                    self._build_options(answer, qtype="chain",
                                        query_word=word, exclude=[mid])
                    return

            elif chain_type == "synonym_of_synonym":
                word = random.choice([w for w in _SYN_MAP if _SYN_MAP[w]])
                mid = random.choice(_SYN_MAP[word])
                if mid in _SYN_MAP:
                    candidates = [s for s in _SYN_MAP[mid] if s != word]
                    if candidates:
                        answer = random.choice(candidates)
                        self.context_tokens = ["synonym", "of", "synonym",
                                               "of", word, "?"]
                        self.working_buffer = ["synonym", "synonym", word]
                        self._build_options(answer, qtype="chain",
                                            query_word=word, exclude=[mid])
                        return

            elif chain_type == "opposite_of_opposite":
                word = random.choice([w for w in _ANT_MAP if _ANT_MAP[w]])
                mid = random.choice(_ANT_MAP[word])
                if mid in _ANT_MAP:
                    candidates = [a for a in _ANT_MAP[mid] if a != word]
                    if candidates:
                        answer = random.choice(candidates)
                        self.context_tokens = ["opposite", "of", "opposite",
                                               "of", word, "?"]
                        self.working_buffer = ["opposite", "opposite", word]
                        self._build_options(answer, qtype="chain",
                                            query_word=word, exclude=[mid])
                        return

        # Fallback to synonym question if no valid chain found
        self._make_synonym_question()

    def _make_odd_one_out_question(self):
        """4 words from same group + 1 outlier. Pick the outlier."""
        source = random.choice(["synonym_group", "category", "intensity"])

        if source == "synonym_group":
            # Pick a word with synonyms, gather the synonym cluster
            base_word = random.choice([w for w in _SYN_MAP if len(_SYN_MAP[w]) >= 1])
            group = [base_word] + _SYN_MAP[base_word]
            # Pick 4 from group
            if len(group) < 4:
                group = group * 3  # repeat if needed
            members = random.sample(group, min(4, len(group)))
            while len(members) < 4:
                members.append(random.choice(group))
            # Outlier: an antonym or unrelated word
            if base_word in _ANT_MAP and _ANT_MAP[base_word]:
                answer = random.choice(_ANT_MAP[base_word])
            else:
                answer = random.choice([w for w in DISTRACTOR_POOL
                                        if w not in group])

        elif source == "category":
            cat_name = random.choice(list(CATEGORIES.keys()))
            cat_members = CATEGORIES[cat_name]
            members = random.sample(cat_members, min(4, len(cat_members)))
            # Outlier from a different category
            other_cats = [c for c in CATEGORIES if c != cat_name]
            other_cat = random.choice(other_cats)
            answer = random.choice(CATEGORIES[other_cat])

        else:  # intensity
            scale = random.choice(INTENSITY_SCALES)
            members = random.sample(scale, min(4, len(scale)))
            # Outlier from a different scale
            other_scales = [s for s in INTENSITY_SCALES if s is not scale]
            answer = random.choice(random.choice(other_scales))

        self.context_tokens = ["which", "does", "not", "belong", "?"]
        # Shuffle members + answer into options
        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        pool = list(members)
        random.shuffle(pool)
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(answer)
            elif pool:
                self._answer_options.append(pool.pop())
            else:
                self._answer_options.append(members[0])
        # Working buffer has all items for WM lookup
        self.working_buffer = list(self._answer_options)

    def _make_relation_id_question(self):
        """Given two words, identify the relationship: synonym/antonym/definition/part_of/intensity."""
        rel_types = ["synonym", "antonym", "definition", "part_of", "intensity"]
        rel = random.choice(rel_types)

        if rel == "synonym":
            w1, w2 = random.choice(SYNONYMS)
            answer = "synonym"
        elif rel == "antonym":
            w1, w2 = random.choice(ANTONYMS)
            answer = "antonym"
        elif rel == "definition":
            defn, w2 = random.choice(DEFINITIONS)
            w1 = defn.split()[0]  # first word of definition as hint
            answer = "definition"
            self.context_tokens = defn.split() + ["and", w2, "?",
                                                   "what", "relation"]
            self.working_buffer = defn.split() + [w2]
            self._answer_correct_idx = random.randint(0, 4)
            self._answer_options = []
            distractors = [r for r in rel_types if r != answer]
            random.shuffle(distractors)
            for i in range(5):
                if i == self._answer_correct_idx:
                    self._answer_options.append(answer)
                elif distractors:
                    self._answer_options.append(distractors.pop())
                else:
                    self._answer_options.append("unrelated")
            return
        elif rel == "part_of":
            w1, w2 = random.choice(PART_WHOLE)
            answer = "part_of"
        else:  # intensity
            scale = random.choice(INTENSITY_SCALES)
            idx1, idx2 = sorted(random.sample(range(len(scale)), 2))
            w1, w2 = scale[idx1], scale[idx2]
            answer = "intensity"

        if random.random() < 0.5:
            w1, w2 = w2, w1

        self.context_tokens = [w1, "and", w2, "?", "what", "relation"]
        self.working_buffer = [w1, w2]

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        distractors = [r for r in rel_types if r != answer]
        random.shuffle(distractors)
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(answer)
            elif distractors:
                self._answer_options.append(distractors.pop())
            else:
                self._answer_options.append("unrelated")

    def _make_homonym_question(self):
        """Given a word with multiple meanings, pick the correct meaning for a context."""
        word, meanings = random.choice(HOMONYMS)
        # Pick one meaning as correct
        answer = random.choice(meanings)
        # Build context clue based on the meaning
        self.context_tokens = ["which", "meaning", "of", word, "?", answer.split()[0]]
        self.working_buffer = [word, answer.split()[0]]

        # Distractors: other meanings of same word + meanings from other homonyms
        other_own = [m for m in meanings if m != answer]
        other_words = [m for hw, ms in HOMONYMS if hw != word for m in ms]
        random.shuffle(other_words)
        distractors = other_own + other_words

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        dist_iter = iter(distractors)
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(answer)
            else:
                self._answer_options.append(next(dist_iter, f"unknown_{i}"))

    # Context sentences for homonyms — (word, meaning_index, sentence tokens)
    _CONTEXT_SENTENCES = [
        ("bank", 0, ["the", "river", "bank", "was", "muddy"]),
        ("bank", 1, ["she", "went", "to", "the", "bank", "to", "deposit", "money"]),
        ("bat", 0, ["the", "bat", "flew", "out", "of", "the", "cave"]),
        ("bat", 1, ["he", "swung", "the", "bat", "and", "hit", "the", "ball"]),
        ("bark", 0, ["the", "bark", "of", "the", "oak", "tree", "was", "rough"]),
        ("bark", 1, ["the", "dog", "began", "to", "bark", "loudly"]),
        ("crane", 0, ["a", "crane", "stood", "in", "the", "shallow", "water"]),
        ("crane", 1, ["the", "crane", "lifted", "the", "heavy", "beam"]),
        ("light", 0, ["the", "light", "from", "the", "lamp", "filled", "the", "room"]),
        ("light", 1, ["the", "box", "was", "very", "light", "to", "carry"]),
        ("match", 0, ["he", "struck", "a", "match", "to", "start", "the", "fire"]),
        ("match", 1, ["the", "tennis", "match", "lasted", "three", "hours"]),
        ("ring", 0, ["she", "wore", "a", "gold", "ring", "on", "her", "finger"]),
        ("ring", 1, ["the", "phone", "began", "to", "ring", "at", "midnight"]),
        ("rock", 0, ["the", "large", "rock", "blocked", "the", "path"]),
        ("rock", 1, ["they", "played", "rock", "music", "at", "the", "concert"]),
        ("seal", 0, ["the", "seal", "sunbathed", "on", "the", "rocks"]),
        ("seal", 1, ["she", "pressed", "the", "wax", "seal", "onto", "the", "letter"]),
        ("spring", 0, ["flowers", "bloom", "in", "spring"]),
        ("spring", 1, ["water", "flowed", "from", "the", "natural", "spring"]),
        ("spring", 2, ["the", "spring", "in", "the", "mattress", "broke"]),
        ("wave", 0, ["a", "huge", "wave", "crashed", "onto", "the", "shore"]),
        ("wave", 1, ["she", "gave", "a", "friendly", "wave", "from", "across", "the", "street"]),
        ("fly", 0, ["a", "fly", "landed", "on", "the", "food"]),
        ("fly", 1, ["birds", "fly", "south", "for", "the", "winter"]),
        ("jam", 0, ["she", "spread", "strawberry", "jam", "on", "the", "toast"]),
        ("jam", 1, ["the", "traffic", "jam", "lasted", "two", "hours"]),
        ("nail", 0, ["she", "painted", "her", "nail", "bright", "red"]),
        ("nail", 1, ["he", "hammered", "the", "nail", "into", "the", "wall"]),
        ("palm", 0, ["she", "held", "the", "coin", "in", "her", "palm"]),
        ("palm", 1, ["the", "tall", "palm", "tree", "swayed", "in", "the", "wind"]),
        ("pitch", 0, ["the", "singer", "hit", "every", "pitch", "perfectly"]),
        ("pitch", 1, ["the", "pitcher", "threw", "the", "pitch", "at", "high", "speed"]),
        ("point", 0, ["the", "point", "of", "the", "knife", "was", "sharp"]),
        ("point", 1, ["the", "team", "scored", "the", "winning", "point"]),
        ("star", 0, ["a", "bright", "star", "shone", "in", "the", "night", "sky"]),
        ("star", 1, ["the", "movie", "star", "signed", "autographs"]),
        ("trunk", 0, ["the", "tree", "trunk", "was", "three", "feet", "wide"]),
        ("trunk", 1, ["the", "elephant", "grabbed", "food", "with", "its", "trunk"]),
        ("trunk", 2, ["she", "put", "the", "luggage", "in", "the", "trunk", "of", "the", "car"]),
        ("well", 0, ["they", "drew", "water", "from", "the", "old", "well"]),
        ("well", 1, ["he", "did", "not", "feel", "well", "after", "eating"]),
    ]

    def _make_context_meaning_question(self):
        """Given a sentence using a homonym, pick the correct meaning."""
        entry = random.choice(self._CONTEXT_SENTENCES)
        word, meaning_idx, sentence = entry

        # Find the homonym data
        homonym_entry = None
        for hw, meanings in HOMONYMS:
            if hw == word:
                homonym_entry = (hw, meanings)
                break

        if not homonym_entry or meaning_idx >= len(homonym_entry[1]):
            self._make_homonym_question()
            return

        correct_meaning = homonym_entry[1][meaning_idx]
        all_meanings = homonym_entry[1]

        self.context_tokens = sentence + ["?", "meaning"]
        self.working_buffer = list(sentence)

        # Distractors: other meanings of same word + meanings from other homonyms
        other_own = [m for m in all_meanings if m != correct_meaning]
        other_words = [m for hw, ms in HOMONYMS if hw != word for m in ms]
        random.shuffle(other_words)
        distractors = other_own + other_words

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        dist_iter = iter(distractors)
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(correct_meaning)
            else:
                self._answer_options.append(next(dist_iter, f"unknown_{i}"))

    def _make_homophone_question(self):
        """Given a definition, pick the correct homophone (not its sound-alike)."""
        group = random.choice(HOMOPHONES)
        # Pick the target word and its definition
        target = random.choice(group)
        if target not in HOMOPHONE_DEFS:
            # Fallback if definition missing
            self._make_synonym_question()
            return
        definition = HOMOPHONE_DEFS[target]

        self.context_tokens = definition.split() + ["?", "which", "spelling"]
        self.working_buffer = definition.split()

        # Distractors: the other homophones in the group + random words
        other_homophones = [w for w in group if w != target]
        other_words = [w for w in DISTRACTOR_POOL
                       if w not in group and w not in HOMOPHONE_DEFS]
        random.shuffle(other_words)
        distractors = other_homophones + other_words

        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        dist_iter = iter(distractors)
        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(target)
            else:
                self._answer_options.append(next(dist_iter, f"unknown_{i}"))

    def _build_options(self, answer: str, qtype: str = "",
                       query_word: str = "", exclude: list[str] | None = None):
        """Build 5 options with answer at random position."""
        self._answer_correct_idx = random.randint(0, 4)
        self._answer_options = []
        excluded = set(exclude or [])
        excluded.add(answer)
        if query_word:
            excluded.add(query_word)

        distractors = [w for w in DISTRACTOR_POOL if w not in excluded]
        # For antonyms, exclude synonyms of query (too confusing)
        if qtype == "antonym" and query_word:
            syn_matches = set(_SYN_MAP.get(query_word, []))
            distractors = [d for d in distractors if d not in syn_matches]
        random.shuffle(distractors)

        for i in range(5):
            if i == self._answer_correct_idx:
                self._answer_options.append(answer)
            elif distractors:
                self._answer_options.append(distractors.pop())
            else:
                self._answer_options.append(f"unknown_{i}")

    def _is_control_available(self, token: str) -> bool:
        from .control_env import CTRL_GENERATE, CTRL_SKIP
        if token in (CTRL_GENERATE, CTRL_SKIP):
            return False
        return super()._is_control_available(token)

    def _get_content_options(self) -> tuple[list[str], int]:
        return list(self._answer_options), self._answer_correct_idx

    def _on_content_selected(self, idx: int, option: str, info: dict) -> float:
        self.total_count += 1
        correct = (idx == self._answer_correct_idx)
        info["correct"] = correct
        info["selected"] = option
        info["expected"] = self._answer_options[self._answer_correct_idx]

        if correct:
            self.correct_count += 1
            reward = 2.0
        else:
            reward = -1.0

        self.round_num += 1
        if self.round_num < self.max_rounds:
            self._new_question()
        else:
            self.submitted = True

        return reward

    def _on_done(self, info):
        accuracy = self.correct_count / max(self.total_count, 1)
        info["accuracy"] = accuracy
        info["correct_count"] = self.correct_count
        info["total_count"] = self.total_count
        info["score"] = self.correct_count

    def step(self, action: int) -> tuple[torch.Tensor, float, bool, dict]:
        obs, reward, done, info = super().step(action)
        if not done:
            reward += -0.02
        return obs, reward, done, info
