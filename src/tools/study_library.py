"""Bounded local reference search. Nothing typed by the model goes to a search provider."""
from hashlib import sha256
import re

# Original short chapters, independent of the question and evaluation sets.
CHAPTERS = {
    "Python expressions": """print(6 + 7) displays 13. Parentheses group an expression. Multiplication comes before addition. print(2 + 3 * 4) displays 14. Use // for integer division and % for a remainder. Run print(17 % 5) and then change the divisor.""",
    "Python variables": """Assign a value with =. Read the name in a later expression. Example:
x = 7
y = x * 3
print(y + 2)
The output is 23. Assign before reading. A missing name produces an error.""",
    "Python lists": """The first position in a list has index zero.
a = [4, 9, 2]
print(a[1])
print(sum(a))
This prints 9 and 15. Try len(a), min(a) and max(a). An index outside the list is an error.""",
    "Python loops": """range(4) visits 0, 1, 2 and 3. Indent the repeated line.
total = 0
for i in range(4):
    total = total + i
print(total)
The running total ends at 6. Change the limit and compare.""",
    "Python decisions": """Use == to compare and = to assign. A colon opens an indented block.
x = 9
if x > 5:
    print(x)
Change x to 3. A false condition skips the indented statement. No imports are needed.""",
    "Reasoning and numbers": "Compare quantities using the same unit. To estimate a total, multiply a typical amount by the count. Check a sum by subtracting one part and comparing the remainder with the other part.",
    "Reading and writing": "Read two passages. Identify a claim and its supporting detail. Close the source. Restate the claim in your own words. Reopen the passage and check each detail. Edit the note if it contradicts the source.",
    "Research and conversation": "Search a title or a keyword. Check the topic before using a result. Ask a specific question. If the response is ambiguous, ask which meaning was intended. Compare the answer with an independent source.",
    "Games and planning": "In connect4 choose a column. Pieces fall to the lowest open row. Four adjacent pieces in a line win. Look for your own immediate win, then an opponent threat. Compare legal moves before committing.",
    "Image rows": "An image has eight rows. A byte controls each row from left to right. The leftmost pixel has weight 128 and the rightmost has weight 1. A row of 255 is white. Try imageGen with repeated letters and compare the result.",
    "Audio patterns": "A sound has eight time slices. Each slice takes eight amplitude bytes, ordered from low to high frequency. Repeat a slice to sustain a sound. Compare audioSlice with the effect of changing the first bytes of an audioGen draft.",
    "Navigation and memory": "Write a destination such as library or game and use skip to travel. Save alternative drafts with optionState. Compare their effects. Revisit a passage using query_backward and query_forward. Check what you can remember after leaving."
}


def book():
    return dict(title="Field guide", chapters=[
        dict(number=i, title=title, tokens=re.findall(r'\n| {4}|[^\s]+', text))
        for i,(title,text) in enumerate(CHAPTERS.items(),1)])


def catalog(books, articles):
    refs = {}
    for item in books:
        for ch in item["chapters"]:
            title = item["title"]+" / "+ch["title"]+" "+str(ch["number"])
            refs[title] = ("book", ch["tokens"])
    for a in articles:
        refs[a["title"]] = ("article", a["tokens"])
    try:
        from src.tools.corpus_sources import passages
        for row in passages():
            if row.get("source") == "wikipedia" and row.get("tokens") and row.get("topic"):
                title = "Wikipedia "+row["topic"]
                if title in refs:
                    title += " "+row["id"]
                refs[title] = ("wikipedia", row["tokens"])
    except (OSError, ValueError, KeyError):
        pass
    return refs


def search(refs, query):
    terms = set(re.findall(r"\w+", query.casefold()[:128])) - {"the","a","of","and","in","is"}
    if not terms:
        return []
    ranked = []
    for title, (_, tokens) in refs.items():
        names = set(re.findall(r"\w+",title.casefold()))
        words = set(re.findall(r"\w+", " ".join(tokens[:256]).casefold()))
        hits = terms & (names | words)
        if hits:
            ranked.append((-(20*(title.casefold()==query.casefold()) +
                             4*len(terms & names) + len(hits)),title))
    return [t for _,t in sorted(ranked)[:7]]


def identity(title, tokens):
    return sha256((title+"\n"+" ".join(tokens)).encode()).hexdigest()[:16]
