import math
from clinical_ir.common import ranked, rrf_two, rrf_multi, with_tail, ndcg10
from clinical_ir.evaluation import p10_max

def test_ranked_and_rrf():
    a={"q":{"d1":3.0,"d2":2.0}}
    b={"q":{"d2":0.9,"d3":0.8}}
    assert ranked(a["q"]) == ["d1","d2"]
    assert ranked(rrf_two(a,b,1.0)["q"])[0] == "d1"
    assert ranked(rrf_two(a,b,0.0)["q"])[0] == "d2"
    assert ranked(rrf_multi([a,b])["q"])[0] == "d2"

def test_with_tail_preserves_candidates():
    run={"q":{"a":3,"b":2,"c":1}}
    fused=with_tail(run,{"q":{"c":5,"b":4}})["q"]
    assert ranked(fused) == ["c","b","a"]

def test_ndcg10():
    score=ndcg10({"relevant":1},["other","relevant"])
    assert math.isclose(score,1/math.log2(3),rel_tol=1e-9)

def test_p10_ceiling():
    qrels={"q1":{"d1":1,"d2":1},"q2":{"d3":1}}
    assert math.isclose(p10_max(qrels),0.15)
