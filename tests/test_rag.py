from rag import chunk, clean, found, is_refusal

RAW = """Health Case Studies
--- End of Page ---
Contents
Case Study #1: Chronic Obstructive Pulmonary Disease (COPD)
Case Study #2: Pneumonia
--- End of Page ---
Case Study #1: Chronic Obstructive Pulmonary
Disease (COPD)
Erin Johns uses home oxygen at 2 litres per minute.
12
--- End of Page ---
Case Study #2: Pneumonia
On day 1 she is started on IV antibiotics.
Appendix: Overview
About the Authors
Glynda Rees is a nursing instructor.
"""


def test_clean_skips_table_of_contents():
    text = clean(RAW)
    assert text.startswith("Case Study #1: Chronic Obstructive Pulmonary\nDisease")
    assert "Contents" not in text


def test_clean_removes_page_markers_and_numbers():
    text = clean(RAW)
    assert "End of Page" not in text
    assert "\n12\n" not in text


def test_chunks_carry_case_study_source():
    chunks = chunk(RAW, size=60, overlap=0)
    by_text = {c["text"]: c["source"] for c in chunks}
    oxygen = next(s for t, s in by_text.items() if "home oxygen" in t)
    antibiotics = next(s for t, s in by_text.items() if "antibiotics" in t)
    assert oxygen == "Case Study #1: Chronic Obstructive Pulmonary Disease (COPD)"
    assert antibiotics == "Case Study #2: Pneumonia"
    authors = next(s for t, s in by_text.items() if "nursing instructor" in t)
    assert authors == "Appendix and back matter"
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_found_ignores_case_and_line_breaks():
    assert found("Don't stop", ["Don’t stop"])  # curly apostrophe in the book
    assert found("2 litres per\nminute", ["Uses home oxygen at 2 Litres per minute."])
    assert not found("4 litres", ["Uses home oxygen at 2 litres per minute."])


def test_is_refusal():
    assert is_refusal("I do not have that information in the provided case studies.")
    assert not is_refusal("She uses 2 litres per minute of oxygen.")


def test_parse_verdict_does_not_confuse_incorrect():
    from evaluate import parse_verdict
    assert parse_verdict("CORRECT")
    assert parse_verdict(" correct.")
    assert not parse_verdict("INCORRECT")
