'''
Tests of prescription_parser.py: the cases it must read, and the ones it must refuse.

Run from this folder:  python -m pytest test_prescription.py -q
'''

import pytest

from prescription_parser import SLOTS, prescription_to_tasks, table_to_tasks


def pills_of(plan, pill):
    for item in plan["items"]:
        if item["pill"] == pill:
            return [item[slot] for slot in SLOTS]
    return None


# Cases that must be read (expected: morning, noon, evening, night)
@pytest.mark.parametrize("text, pill, expected", [
    ("Amoxicilline 500 mg\n1-0-1-0", "amox", [1, 0, 1, 0]),                     # dosage on the next line
    ("Brufen 400mg 1-1-1", "ibu", [1, 1, 1, 0]),                                  # 3 numbers, brand name
    ("Calcium : 2 cp le matin et 1 le soir", "cal", [2, 0, 1, 0]),                # French
    ("Ibuprofen 200 mg, 1 tablet morning and evening", "ibu", [1, 0, 1, 0]),      # English, shared count
    ("Amoxicillin 1 Tablette morgens und abends", "amox", [1, 0, 1, 0]),          # German
    ("Calcium 2 comprimés matin et soir", "cal", [2, 0, 2, 0]),                   # "2" for both
    ("Ibuprofène\nMatin 1  Midi 0  Soir 1  Nuit 0", "ibu", [1, 0, 1, 0]),         # number after the slot
    ("Amoxici11ine 500mg 1-0-1-0", "amox", [1, 0, 1, 0]),                         # OCR typo: l read as 1
    ("Amoxi-Mepha 750 1 cp au coucher", "amox", [0, 0, 0, 1]),                    # brand with a dash
    ("Cal 1–0–0–0", "cal", [1, 0, 0, 0]),                                         # short name, long dash
    ("Algifor\nun comprimé à midi", "ibu", [0, 1, 0, 0]),                         # number written in letters
])
def test_read(text, pill, expected):
    plan = prescription_to_tasks(text.splitlines())
    assert plan["ok"], plan["errors"]
    assert pills_of(plan, pill) == expected


def test_full_prescription():
    text = """Dr méd. Jean Dupont, FMH Médecine interne
    Rue du Midi 12, 1003 Lausanne
    Lausanne, le 11-11-2026
    Amoxicilline 500 mg   1-0-1-0
    Calcimagon 2-0-0-0
    Brufen 400 mg
    1 cp au coucher
    Signature"""
    plan = prescription_to_tasks(text.splitlines())
    assert plan["ok"], plan["errors"]
    assert [t["task"] for t in plan["tasks"]] == [
        "Put the amox pill in the circle compartment.",
        "Put the cal pill in the circle compartment.",
        "Put the cal pill in the circle compartment.",
        "Put the amox pill in the triangle compartment.",
        "Put the ibu pill in the square compartment.",
    ]
    assert any("Rue du Midi" in w for w in plan["warnings"])        # an address is not a dosage
    assert any("cal pill in the circle" in w for w in plan["warnings"])   # generalisation cell


# Cases that must be refused
@pytest.mark.parametrize("text, reason", [
    ("Amoxicilline ½-0-1-0", "split"),
    ("Calcium 1/2 cp le soir", "split"),
    ("Ibuprofen 400 mg 3x/jour", "when"),
    ("Brufen twice daily", "when"),
    ("Amoxicilline 500 mg\nParacétamol 500 mg 1-0-1-0", "known medication"),     # unknown drug must not vanish
    ("Paracetamol 1 cp le soir", "known medication"),
    ("Amoxicilline 1-0-1-0\nParacetamol 500 mg matin et soir", "known medication"),
    ("Calcium 5-0-0-0", "OCR error"),
    ("Amoxicilline 500 mg", "no dosage"),
    ("Dr. Dupont\nLausanne", "no known medication"),
    ("Calcium 3-0-0-0\nAmoxicilline 2-0-0-0", "do not fit"),
])
def test_refused(text, reason):
    plan = prescription_to_tasks(text.splitlines())
    assert not plan["ok"]
    assert any(reason in e for e in plan["errors"]), plan["errors"]


def test_short_name_not_inside_other_words():
    plan = prescription_to_tasks(["Vocal local 1-0-0-0"])
    assert not plan["ok"] and len(plan["items"]) == 0


def test_date_is_not_a_dosage():
    plan = prescription_to_tasks(["Ordonnance du 11-11-2026", "Amoxicilline 1-0-1-0"])
    assert plan["ok"] and pills_of(plan, "amox") == [1, 0, 1, 0]


def test_table_corrected_on_phone():
    plan = table_to_tasks([["ibu", 0, 1, 0, 0], ["amox", 1, 0, 0, 0]])
    assert plan["ok"]
    assert [t["task"] for t in plan["tasks"]] == ["Put the amox pill in the circle compartment.",
                                                  "Put the ibu pill in the cross compartment."]
    assert not table_to_tasks([["aspirin", 1, 0, 0, 0]])["ok"]


def test_sample_prescription():
    '''The text of sample_prescription.jpg: one pill per compartment, all in trained cells.'''
    text = """Dr méd. Jean Dupont
    Avenue de la Gare 10, 1003 Lausanne
    Lausanne, le 12.11.2026
    ORDONNANCE
    Amoxicilline 500 mg
    1-0-0-0 pendant 7 jours
    Ibuprofène 400 mg
    1 cp à midi
    Calcimagon 500 mg
    1 comprimé le soir
    Nastizol
    1 cp au coucher"""
    plan = prescription_to_tasks(text.splitlines())
    assert plan["ok"], plan["errors"]
    assert plan["warnings"] == []
    assert [t["task"] for t in plan["tasks"]] == [
        "Put the amox pill in the circle compartment.",
        "Put the ibu pill in the cross compartment.",
        "Put the cal pill in the triangle compartment.",
        "Put the nast pill in the square compartment.",
    ]
