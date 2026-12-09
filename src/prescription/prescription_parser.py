'''
Reads the text of a prescription and turns it into robot tasks.

The robot was trained with one sentence per pill: "Put the amox pill in the circle compartment."
So I need to cut the prescription into: which pill, which compartment, how many times.
Doctors write the dosage in two ways:
    - the Swiss "1-0-1-0" notation (morning-noon-evening-night), which fits my 4 compartments exactly
    - with words: "1 cp le matin et 2 le soir", "1 tablet morning and evening", "morgens und abends"

The robot must never guess with a medication: if something is not clear (unknown drug, half tablet,
"3x/jour" without the times...), it becomes an error and nothing is sent to the robot.

If you want to test this file: python prescription_parser.py
'''

import re
import time
import unicodedata
from difflib import SequenceMatcher

# Same sentence as the master list in record_pills_2.ps1 (my_rollout.py then swaps the pill name for its colour)
TASK_TEMPLATE = "Put the {pill} pill in the {symbol} compartment."

SLOTS = ["morning", "noon", "evening", "night"]
SLOT_TO_SYMBOL = {"morning": "circle", "noon": "cross", "evening": "triangle", "night": "square"}

# The 12 train cells of so101_pill_sorting_medoc (copied from record_pills_2.ps1).
# The 4 others are the generalisation test cells: the robot never saw them during training.
TRAINED_TASKS = [
    "Put the amox pill in the circle compartment.",
    "Put the amox pill in the cross compartment.",
    "Put the amox pill in the triangle compartment.",
    "Put the nast pill in the circle compartment.",
    "Put the nast pill in the triangle compartment.",
    "Put the nast pill in the square compartment.",
    "Put the cal pill in the cross compartment.",
    "Put the cal pill in the triangle compartment.",
    "Put the cal pill in the square compartment.",
    "Put the ibu pill in the circle compartment.",
    "Put the ibu pill in the cross compartment.",
    "Put the ibu pill in the square compartment.",
]

# What can be written on a prescription for each pill (key = YOLO class name, as in PILL_TO_COLOUR)
PILL_NAMES = {
    "amox": ["amoxicillin", "amoxicilline", "amoxicillinum", "amoxi-mepha", "clamoxyl", "amox"],
    "cal": ["calcium", "calcimagon", "cal"],
    "ibu": ["ibuprofen", "ibuprofene", "ibuprofenum", "brufen", "algifor", "irfen", "ibu"],
    "nast": ["nastizol"],     # TODO: add the full name (and brand names) of nast
}

# Words for each compartment (FR / EN / DE / IT), lower case and without accents
SLOT_WORDS = {
    "morning": ["morning", "matin", "matinee", "morgens", "morgen", "fruh", "mattina", "mattino"],
    "noon": ["noon", "midday", "lunch", "midi", "mittags", "mittag", "mezzogiorno", "pranzo"],
    "evening": ["evening", "soir", "soiree", "abends", "abend", "sera"],
    "night": ["night", "bedtime", "nuit", "coucher", "nachts", "nacht", "notte"],
}
NUMBER_WORDS = {"un": 1, "une": 1, "one": 1, "ein": 1, "eine": 1, "einen": 1, "uno": 1, "una": 1,
                "deux": 2, "two": 2, "zwei": 2, "due": 2, "trois": 3, "three": 3, "drei": 3, "tre": 3,
                "quatre": 4, "four": 4, "vier": 4, "quattro": 4}
HALF_WORDS = ["demi", "demie", "half", "halbe", "halb", "mezza", "mezzo"]
UNIT_WORDS = ["cp", "cpr", "cpe", "comprime", "comprimes", "gelule", "gelules", "capsule", "capsules", "caps",
              "tablet", "tablets", "tab", "tabs", "pill", "pills", "tablette", "tabletten", "kapsel", "kapseln",
              "stk", "stuck", "dragee", "dragees", "compressa", "compresse", "pastiglia"]
FILLER_WORDS = ["prendre", "posologie", "dose", "dosage", "schema", "take", "einnehmen", "dosierung",
                "avant", "apres", "pendant", "repas", "before", "after", "with", "meal", "meals", "food",
                "essen", "mahlzeit", "jours", "days", "tage", "giorni"]

MAX_PILLS_PER_COMPARTMENT = 4   # what fits in one compartment
MAX_PILLS_SAME_SLOT = 4         # more than this for one drug is more likely an OCR error than a real dose
FUZZY_THRESHOLD = 0.82          # how close an OCR word must be to a drug name (names of 5 letters or more)
CONTINUATION_LINES = 2          # the dosage can be up to 2 lines under the drug name

SLOT_OF_WORD = {}
for slot, words in SLOT_WORDS.items():
    for word in words:
        SLOT_OF_WORD[word] = slot

# "500 mg" must never be read as 500 pills
STRENGTH = re.compile(r"\d+(?:[.,]\d+)?\s*(?:mg|g|mcg|µg|ug|ml|ui|iu|mmol|%)\b")
# One count = one digit (or "0.5"). The look-arounds stop dates (11-11-2026) from matching.
NUM = r"(\d(?:[.,](?:5|25))?)(?!\d)"
DASH_NOTATION = re.compile(rf"(?<![\d.,/-]){NUM}\s*-\s*{NUM}\s*-\s*{NUM}(?:\s*-\s*{NUM})?(?![\d.,]|\s*-\s*\d)")
FREQUENCY = re.compile(r"\b\d\s*x\b|\bx\s*\d\b|fois par jour|par jour|times? (?:a|per) day|\bper day\b|\bdaily\b|"
                       r"\btwice\b|\bbid\b|\btid\b|\bqid\b|\bqd\b|taglich|pro tag|al giorno")


def clean_text(text):
    '''Lower case, no accents, one kind of dash, "½" and "1/2" become "0.5".'''
    text = text.replace("½", " 0.5 ").replace("¼", " 0.25 ")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[‐-―−]", "-", text)          # – — − become -
    text = re.sub(r"(?<!\d)1\s*/\s*2(?!\d)", " 0.5 ", text)
    return text


def find_pills(line):
    '''Returns the pills of PILL_NAMES written in the line. Tolerates OCR typos ("Amoxici11ine").'''
    words = re.findall(r"[a-z0-9]+", line)
    # OCR often reads l as 1 and o as 0 inside a word: fix the words that are mostly letters
    fixed = []
    for w in words:
        if sum(c.isalpha() for c in w) >= 3:
            w = w.replace("0", "o").replace("1", "l").replace("5", "s")
        fixed.append(w)
    candidates = fixed + [a + b for a, b in zip(fixed, fixed[1:])]     # "amoxi" + "mepha"

    found = []
    for pill, names in PILL_NAMES.items():
        for name in names:
            name = clean_text(name).replace("-", "")
            if len(name) < 5:
                match = name in fixed            # short names ("cal", "ibu") must be exact, or "local" = calcium
            else:
                match = any(SequenceMatcher(None, name, c).ratio() >= FUZZY_THRESHOLD
                            for c in candidates if abs(len(c) - len(name)) <= 3)
            if match and pill not in found:
                found.append(pill)
    return found


def to_number(word):
    try:
        return float(word.replace(",", "."))
    except ValueError:
        return None


def read_dosage(line):
    '''
    Reads how many pills go in each compartment.
    kind: "dash" (1-0-1-0), "words" (matin et soir), "frequency" (3x/jour, refused) or None (no dosage).
    '''
    dosage = {"kind": None, "counts": None, "errors": [], "warnings": []}
    text = STRENGTH.sub(" ", line)

    # 1. "1-0-1-0"
    m = DASH_NOTATION.search(text)
    if m:
        dosage["kind"] = "dash"
        values = [to_number(v) for v in m.groups() if v is not None]
        if any(v != int(v) for v in values):
            dosage["errors"].append(f"half tablet in '{m.group(0)}': the robot cannot split pills")
            return dosage
        if len(values) == 3:                     # "1-0-1": nothing at night
            values.append(0)
            dosage["warnings"].append(f"'{m.group(0)}' has 3 numbers: read as morning-noon-evening")
        dosage["counts"] = dict(zip(SLOTS, [int(v) for v in values]))
        return dosage

    # 2. words
    words = re.findall(r"\d+(?:[.,]\d+)?|[a-z]+", text)
    slot_words = [(i, SLOT_OF_WORD[w]) for i, w in enumerate(words) if w in SLOT_OF_WORD]
    if slot_words:
        dosage["kind"] = "words"
        counts = {s: 0 for s in SLOTS}
        # "Matin 1  Midi 0  Soir 1": the number comes AFTER every slot word
        number_after = all(i + 1 < len(words) and to_number(words[i + 1]) is not None for i, _ in slot_words)
        last_count = None
        for i, slot in slot_words:
            count = None
            if number_after:
                window = [words[i + 1]]
            else:
                window = list(reversed(words[max(0, i - 3):i]))      # the 3 words before, closest first
            for w in window:
                if w in SLOT_OF_WORD:            # "matin et soir": stop at the previous slot word
                    break
                if w in HALF_WORDS:
                    dosage["errors"].append(f"half tablet ('{w}'): the robot cannot split pills")
                    return dosage
                if w[0].isdigit():
                    value = to_number(w)
                else:
                    value = NUMBER_WORDS.get(w)
                if value is None:
                    continue
                if value != int(value):
                    dosage["errors"].append(f"'{w}' tablet for {slot}: the robot cannot split pills")
                    return dosage
                if value <= 9:
                    count = int(value)
                break                            # first number found, even a big one (box size)
            if count is None:                    # "2 tablets morning and evening": the 2 is for both
                count = last_count if last_count is not None else 1
            counts[slot] += count
            last_count = count
        dosage["counts"] = counts
        return dosage

    # 3. "3x/jour", "twice daily": says how often but not which compartment
    if FREQUENCY.search(text):
        dosage["kind"] = "frequency"
        dosage["errors"].append("gives how often but not when (morning/noon/evening/night)")
    return dosage


def looks_like_new_drug(line):
    '''
    A dosage line under a drug can be ANOTHER drug that is not in PILL_NAMES
    ("Paracetamol 500 mg 1-0-1-0" under "Amoxicilline 500 mg"). If I attached it, amox would get
    the dosage of the paracetamol. A strength (mg) or an unknown long first word = a new drug.
    '''
    if STRENGTH.search(line):
        return True
    first = re.match(r"\s*([a-z]+)", line)
    if first and len(first.group(1)) >= 5:
        w = first.group(1)
        known = w in SLOT_OF_WORD or w in UNIT_WORDS or w in NUMBER_WORDS or w in HALF_WORDS or w in FILLER_WORDS
        return not known
    return False


def read_prescription(lines):
    '''
    OCR lines -> items, errors, warnings.
    item = {"pill": "amox", "morning": 1, "noon": 0, "evening": 1, "night": 0, "lines": [...]}
    '''
    items, errors, warnings = [], [], []
    current = None            # item being filled
    has_dosage = False
    lines_since_pill = 0

    for raw in lines:
        line = clean_text(raw)
        pills = find_pills(line)
        dosage = read_dosage(line)

        if pills:
            if current is not None and not has_dosage:
                errors.append(f"{current['pill']}: no dosage found (expected 1-0-1-0 or 'matin et soir')")
            if len(pills) > 1:
                errors.append(f"several medications on one line, I can't tell whose dosage it is: '{raw}'")
                current, has_dosage = None, True
                continue
            current = {"pill": pills[0], "morning": 0, "noon": 0, "evening": 0, "night": 0, "lines": [raw]}
            items.append(current)
            has_dosage = False
            lines_since_pill = 0

        elif dosage["kind"] is not None:
            lines_since_pill += 1
            new_drug = looks_like_new_drug(line)
            if current is None or has_dosage or lines_since_pill > CONTINUATION_LINES or new_drug:
                # A dosage without a known drug in front: probably a drug that is not in PILL_NAMES.
                # A bare time word can be an address ("Rue du Midi 12"): only a warning, the human check sees it.
                words = re.findall(r"[a-z]+", line)
                if dosage["kind"] == "dash" or new_drug or any(w in UNIT_WORDS for w in words):
                    errors.append(f"dosage without a known medication: '{raw}' (drug not in PILL_NAMES, or misread)")
                else:
                    warnings.append(f"ignored a line with a time of day: '{raw}' (check no drug is missing)")
                continue
            current["lines"].append(raw)

        else:
            if current is not None:
                lines_since_pill += 1
            continue

        if dosage["kind"] is None:            # drug name alone, the dosage may come on the next line
            continue
        if dosage["errors"]:
            errors += [f"{current['pill']}: {e}" for e in dosage["errors"]]
            has_dosage = True
            continue
        warnings += [f"{current['pill']}: {w}" for w in dosage["warnings"]]
        current.update(dosage["counts"])
        has_dosage = True

    if current is not None and not has_dosage:
        errors.append(f"{current['pill']}: no dosage found (expected 1-0-1-0 or 'matin et soir')")
    if not items and not errors:
        errors.append("no known medication found: is the photo sharp and the drug in PILL_NAMES?")
    for item in items:
        for slot in SLOTS:
            if item[slot] > MAX_PILLS_SAME_SLOT:
                errors.append(f"{item['pill']}: {item[slot]} pills for {slot} looks like an OCR error")
    return items, errors, warnings


def make_tasks(items, errors=None, warnings=None, ocr_lines=None):
    '''
    Items -> plan. One task = one pill = one episode, like in the dataset.
    The compartments are filled in order: morning, noon, evening, night.
    '''
    errors = list(errors or [])
    warnings = list(warnings or [])

    # Same drug written twice: add the pills but tell the user
    merged = {}
    for item in items:
        if item["pill"] in merged:
            warnings.append(f"{item['pill']} is written twice: the pills were added")
            for slot in SLOTS:
                merged[item["pill"]][slot] += item[slot]
        else:
            merged[item["pill"]] = {slot: item[slot] for slot in SLOTS}

    for pill, counts in merged.items():
        if pill not in PILL_NAMES:
            errors.append(f"{pill}: unknown pill, the robot was not trained on it")
        elif sum(counts.values()) == 0:
            errors.append(f"{pill}: 0 pills in every compartment")

    for slot in SLOTS:
        total = sum(counts[slot] for counts in merged.values())
        if total > MAX_PILLS_PER_COMPARTMENT:
            errors.append(f"{slot}: {total} pills do not fit in one compartment (max {MAX_PILLS_PER_COMPARTMENT})")

    tasks = []
    for slot in SLOTS:
        for pill, counts in merged.items():
            if pill not in PILL_NAMES:
                continue
            for _ in range(counts[slot]):
                task = TASK_TEMPLATE.format(pill=pill, symbol=SLOT_TO_SYMBOL[slot])
                tasks.append({"task": task, "pill": pill, "slot": slot})

    untrained = sorted(set(t["task"] for t in tasks if t["task"] not in TRAINED_TASKS))
    for task in untrained:
        warnings.append(f"never seen in training (generalisation cell): '{task}'")

    plan = {
        "id": time.strftime("%Y%m%d_%H%M%S"),
        "items": [dict(pill=pill, **counts) for pill, counts in merged.items()],
        "tasks": tasks,
        "errors": errors,
        "warnings": warnings,
        "ocr_lines": list(ocr_lines or []),
    }
    plan["ok"] = len(errors) == 0 and len(tasks) > 0
    return plan


def prescription_to_tasks(lines):
    items, errors, warnings = read_prescription(lines)
    return make_tasks(items, errors, warnings, ocr_lines=lines)


def table_to_tasks(rows, ocr_lines=None):
    '''Same as prescription_to_tasks but from the table corrected on the phone: [pill, morning, noon, evening, night].'''
    items, errors = [], []
    for row in rows:
        if not row or not str(row[0]).strip():
            continue
        pill = str(row[0]).strip().lower()
        try:
            counts = [int(float(x)) for x in row[1:5]]
        except (ValueError, TypeError):
            errors.append(f"{pill}: the numbers must be whole numbers")
            continue
        if len(counts) != 4 or min(counts) < 0:
            errors.append(f"{pill}: 4 positive numbers expected")
            continue
        items.append(dict(pill=pill, **dict(zip(SLOTS, counts))))
    return make_tasks(items, errors, ocr_lines=ocr_lines)


def plan_table(plan):
    '''Rows shown on the phone: pill, then one column per compartment.'''
    return [[item["pill"]] + [item[slot] for slot in SLOTS] for item in plan["items"]]


def main():
    example = """Dr méd. Jean Dupont, Rue du Midi 12, 1003 Lausanne
    Amoxicilline 500 mg
    1-0-1-0 pendant 7 jours
    Calcimagon 500 mg   2 comprimés le matin
    Brufen 400 mg   1 cp au coucher"""
    plan = prescription_to_tasks(example.splitlines())
    print("ok:", plan["ok"])
    for e in plan["errors"]:
        print("ERROR:", e)
    for w in plan["warnings"]:
        print("warning:", w)
    for i, t in enumerate(plan["tasks"]):
        print(f"{i + 1}. {t['task']}")


if __name__ == "__main__":

    main()
