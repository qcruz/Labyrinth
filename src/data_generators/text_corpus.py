"""
Text Corpus — Natural language text for focus-driven reading.

Provides diverse, well-structured text covering domains the WM
knows about. Each sentence is a potential candidate for the AN
to focus on and reinforce in the WM.

Categories:
  - Geography (countries, capitals, continents)
  - Science (elements, properties)
  - Taxonomy (animals, categories)
  - Temporal (days, months, sequences)
  - General knowledge (simple factual statements)
  - Noise (scrambled, irrelevant — tests selectivity)

The AN should learn to focus on well-structured sentences and
skip noise. This corpus replaces hand-written test data in the
continuous reading pipeline.
"""

import random


# ── Geography corpus ──

GEOGRAPHY = """
France is a country in Europe. The capital of France is Paris.
Paris is one of the largest cities in Europe.
Germany is located in central Europe. Berlin is the capital of Germany.
Japan is an island country in Asia. Tokyo is the capital of Japan.
Tokyo is one of the most populated cities in the world.
Brazil is the largest country in South America. Brasilia is its capital.
Egypt is a country in North Africa. Cairo is the capital of Egypt.
Cairo is located along the Nile river.
India is a large country in South Asia. Delhi is the capital of India.
China is in East Asia. Beijing is the capital of China.
Russia is the largest country by area. Moscow is the capital of Russia.
Mexico is in North America. Mexico City is its capital.
Canada is north of the United States. Ottawa is the capital of Canada.
Australia is both a country and a continent. Canberra is its capital.
Italy is a country in southern Europe. Rome is the capital of Italy.
Spain is in southwestern Europe. Madrid is the capital of Spain.
Turkey spans Europe and Asia. Ankara is the capital of Turkey.
Argentina is in South America. Buenos Aires is its capital.
Kenya is a country in East Africa. Nairobi is the capital of Kenya.
Thailand is in Southeast Asia. Bangkok is the capital of Thailand.
Sweden is in Northern Europe. Stockholm is the capital of Sweden.
Europe contains many countries including France Germany and Italy.
Asia is the largest continent and includes Japan India and China.
Africa is a continent that includes Egypt and Kenya.
South America includes Brazil and Argentina.
"""

# ── Science corpus ──

SCIENCE = """
Hydrogen is the lightest element. It has the symbol H and atomic number 1.
Hydrogen is a gas at room temperature.
Helium is the second lightest element. Its symbol is He and its atomic number is 2.
Helium is also a gas and is used in balloons.
Carbon has the symbol C and atomic number 6. Carbon is a solid.
Carbon is essential for all known life on Earth.
Nitrogen has the symbol N and atomic number 7. It is a gas.
Nitrogen makes up most of the atmosphere.
Oxygen has the symbol O and atomic number 8. Oxygen is a gas.
Living things need oxygen to breathe.
Iron has the symbol Fe and atomic number 26. Iron is a solid metal.
Iron is used in construction and manufacturing.
Gold has the symbol Au and atomic number 79. Gold is a solid.
Gold is a precious metal valued for its rarity.
Silver has the symbol Ag and atomic number 47. Silver is a solid.
Copper has the symbol Cu and atomic number 29. Copper is a solid metal.
Lead has the symbol Pb and atomic number 82. Lead is a solid.
"""

# ── Taxonomy corpus ──

TAXONOMY = """
A dog is a mammal. Dogs are loyal companion animals.
A cat is a mammal. Cats are independent and curious animals.
A whale is a mammal that lives in the ocean.
A bat is a mammal that can fly.
An eagle is a bird. Eagles are powerful birds of prey.
A sparrow is a small bird. Sparrows are common in many cities.
A penguin is a bird that cannot fly.
A salmon is a fish. Salmon swim upstream to lay eggs.
A shark is a fish that lives in the ocean.
A snake is a reptile. Snakes are cold blooded and have no legs.
A lizard is a reptile. Many lizards can regrow their tails.
A turtle is a reptile with a hard shell.
A bee is an insect. Bees produce honey and pollinate flowers.
An ant is an insect. Ants live in large colonies.
A butterfly is an insect with colorful wings.
Mammals are warm blooded animals that have fur or hair.
Birds are animals that have feathers and beaks.
Fish live in water and breathe through gills.
Reptiles are cold blooded animals with scales.
Insects have six legs and often have wings.
An apple is a fruit. Apples grow on trees.
A carrot is a vegetable. Carrots are orange root vegetables.
A tomato is a fruit that is often used as a vegetable.
"""

# ── Temporal corpus ──

TEMPORAL = """
Monday is the first day of the work week.
Tuesday comes after Monday.
Wednesday is the middle of the work week.
Thursday comes after Wednesday.
Friday is the last day of the work week.
Saturday comes after Friday and is part of the weekend.
Sunday is the last day of the week.
January is the first month of the year.
February follows January and is the shortest month.
March comes after February.
April follows March and is known for spring weather.
May comes after April.
June follows May and marks the start of summer.
July comes after June.
August follows July.
September comes after August and marks the start of fall.
October follows September.
November comes after October.
December is the last month of the year.
"""

# ── Noise corpus (tests selectivity) ──

NOISE = """
jump blue fast purple sing red green yellow orange.
the the the is is is of of of to to.
capital capital capital France France France is is is.
random words without any meaning or logical structure here today.
purple monkey dishwasher blue fast jump sing fly.
yesterday tomorrow maybe never always sometimes perhaps often.
aaaa bbbb cccc dddd eeee ffff gggg hhhh.
run fly swim walk talk eat sleep drink think feel.
one two three blue red fast slow big small tall.
noise more noise and even more meaningless noise here today.
blurp zazzle fwip kronk spling morble tazzik.
very very very good good good nice nice nice great.
"""


def get_corpus(include_noise: bool = True) -> str:
    """Return the full text corpus."""
    parts = [GEOGRAPHY, SCIENCE, TAXONOMY, TEMPORAL]
    if include_noise:
        parts.append(NOISE)
    return "\n".join(parts)


def get_corpus_segments(include_noise: bool = True) -> list[list[str]]:
    """Return tokenized corpus segments."""
    text = get_corpus(include_noise)
    segments = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        tokens = []
        for word in line.lower().split():
            clean = word.strip(".,!?;:'\"()[]")
            if clean:
                if len(clean) > 3 and clean.endswith("s") and not clean.endswith("ss"):
                    tokens.append(clean[:-1])
                else:
                    tokens.append(clean)
        if len(tokens) >= 3:
            segments.append(tokens)
    return segments


def corpus_stats() -> dict:
    """Return corpus statistics."""
    segs = get_corpus_segments(include_noise=True)
    good_segs = get_corpus_segments(include_noise=False)
    noise_segs = []
    for line in NOISE.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        tokens = [w.strip(".,!?;:'\"()[]").lower() for w in line.split() if w.strip(".,!?;:'\"()[]")]
        if len(tokens) >= 3:
            noise_segs.append(tokens)

    all_tokens = set()
    for seg in segs:
        all_tokens.update(seg)

    return {
        "total_segments": len(segs),
        "good_segments": len(good_segs),
        "noise_segments": len(noise_segs),
        "unique_tokens": len(all_tokens),
    }
