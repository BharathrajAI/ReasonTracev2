from reasontrace.llm.parsing import extract_json, parse_label

L = ["SUPPORTED", "NOT SUPPORTED"]

def test_not_supported_not_misread():
    assert parse_label("NOT SUPPORTED", L) == "NOT SUPPORTED"
    assert parse_label("Not supported.", L) == "NOT SUPPORTED"
    assert parse_label("SUPPORTED.", L) == "SUPPORTED"

def test_garbage_is_unknown():
    assert parse_label("I think maybe", L) == "UNKNOWN"
    assert parse_label("", L) == "UNKNOWN"

def test_json_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"claims": ["x"]} done') == {"claims": ["x"]}
    assert extract_json("not json") is None
