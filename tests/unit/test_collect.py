from researchagent.ingestion.collect import arxiv_id, parse_feed

FEED = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/2005.11401v4</id><title>Un
  titre</title><published>2020-05-22T00:00:00Z</published>
<author><name>A</name></author><category term="cs.CL"/></entry></feed>"""


def test_arxiv_id_sans_version():
    assert arxiv_id("http://arxiv.org/abs/2005.11401v4") == "2005.11401"


def test_parse_feed():
    paper = parse_feed(FEED)[0]
    assert paper["title"] == "Un titre"
    assert paper["published"] == "2020-05-22"
