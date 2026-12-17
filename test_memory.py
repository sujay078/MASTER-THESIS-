"""Small constructed fixtures only. Run python -B -m unittest -v."""
import unittest
import json
from pathlib import Path
import memory_study as m

def fixture(n=16):
    return dict(question_id="test",question="orange",
        haystack_dates=["2026-03-%02d"%(i+1) for i in range(n)],
        haystack_session_ids=[str(i) for i in range(n)],answer_session_ids=["0"],
        haystack_sessions=[[dict(role="user",content="my orange" if i==0 else "example %d"%i,has_answer=i==0),
                            dict(role="assistant",content="synthetic test "*9)] for i in range(n)])

class Study(unittest.TestCase):
    def test_capacity(self):
        h=m.observed_history(fixture())
        for p in m.POLICIES:
            for b in (25,50,75):
                ms,fs,n,u=m.snapshot(h,p,b)
                self.assertLessEqual(u,n if p=="Store" else n*b//100)
                self.assertEqual((ms,fs,n,u),m.snapshot(h,p,b))
    def test_future_question(self):
        a=fixture()
        b=dict(a,question="new",answer_session_ids=["2"])
        self.assertEqual(m.observed_history(a),m.observed_history(b))
    def test_lexical(self):
        r=m.evaluate([fixture()],"Store",50,"BM25")
        self.assertEqual((r["eligible"],r["recovered_pct"]),(1,100))
    def test_short_view(self):
        for p in m.POLICIES:
            results=[m.evaluate([fixture(5)],p,50,mode) for mode in m.MODES]
            self.assertEqual(results[0],results[1])
            self.assertEqual(results[0],results[2])
    def test_one_session(self):
        for p in ("FIFO","Smart"):
            self.assertEqual(m.evaluate([fixture(1)],p,50,"BM25")["saved_pct"],100)
    def test_abstention(self):
        a=fixture()
        a["question_id"]="test_abs"
        self.assertIsNone(m.evaluate([a],"Core",50,"BM25")["recovered_pct"])
    def test_aggregates(self):
        data = json.loads(Path(__file__).with_name("Aggregates.json").read_bytes())
        for label, count in zip(("benchmark","development","remaining","retrospective"),(470,116,354,219)):
            self.assertEqual(len(data[label]),18)
            for row in data[label].values():
                self.assertEqual(row["eligible"],count)
                self.assertLessEqual(row["after"],row["before"])
                self.assertLessEqual(row["before"],row["retained"])
        self.assertEqual(data["benchmark"]["Fusion|Core"]["before"],91.66)
        self.assertEqual(data["retrospective"]["Fusion|Core"]["before"],92.27)

if __name__=="__main__":
    unittest.main()
