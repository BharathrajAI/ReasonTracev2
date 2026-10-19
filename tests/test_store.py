from reasontrace.memory import MemoryStore

def test_supersession(tmp_path):
    s = MemoryStore(str(tmp_path / "m.db"))
    a = s.add("lives in Chennai", created_at=1)
    b = s.add("moved to Bangalore", supersedes=a.id, created_at=2)
    mems = s.all()
    assert [m.id for m in mems] == [a.id, b.id]
    assert mems[1].supersedes == a.id
