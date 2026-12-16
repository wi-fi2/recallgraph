"""Supersession and bitemporal queries."""

from recallgraph.store import Fact, Store, norm_time


def fact(rel, obj, valid_from, recorded_at=None, exclusive=True, subject="user", valid_to=None, turn="S01.1"):
    return Fact(subject, rel, obj, valid_from, recorded_at or valid_from, turn, exclusive, valid_to)


def test_norm_time_pads_partial_dates():
    assert norm_time("2023-05") == "2023-05-01T00:00"
    assert norm_time("2023-5-7") == "2023-05-07T00:00"
    assert norm_time("2023-05-20T10:30") == "2023-05-20T10:30"
    assert norm_time("someday") is None


def test_newer_fact_on_exclusive_relation_supersedes_older():
    st = Store()
    b = st.add_fact(fact("lives_in", "bengaluru", "2024-01-14"))
    p = st.add_fact(fact("lives_in", "pune", "2025-01-03"))
    assert st.valid_to(b) == "2025-01-03T00:00"
    assert st.valid_to(p) is None
    assert st.superseded_by(b) == [p]
    assert st.latest(b) == p
    assert st.stats()["supersedes"] == 1


def test_chain_of_updates_resolves_to_newest():
    st = Store()
    a = st.add_fact(fact("personal_best_10k", "58:40", "2024-01-14"))
    b = st.add_fact(fact("personal_best_10k", "54:55", "2024-09-15"))
    c = st.add_fact(fact("personal_best_10k", "53:12", "2025-03-30"))
    assert st.latest(a) == c
    assert st.valid_to(a) == "2024-09-15T00:00" and st.valid_to(b) == "2025-03-30T00:00"
    assert st.facts_as_of("2025-06-01") == [c]


def test_non_exclusive_relations_accumulate():
    st = Store()
    paris = st.add_fact(fact("visited", "paris", "2024-01-01", exclusive=False))
    rome = st.add_fact(fact("visited", "rome", "2024-05-01", exclusive=False))
    assert st.valid_to(paris) is None
    assert set(st.facts_as_of("2024-06-01")) == {paris, rome}


def test_restating_the_same_value_does_not_supersede():
    st = Store()
    st.add_fact(fact("lives_in", "pune", "2024-01-01"))
    st.add_fact(fact("lives_in", "pune", "2024-06-01"))
    assert st.stats()["supersedes"] == 0


def test_different_subjects_do_not_interact():
    st = Store()
    a = st.add_fact(fact("lives_in", "pune", "2024-01-01"))
    st.add_fact(fact("lives_in", "delhi", "2024-06-01", subject="sister"))
    assert st.valid_to(a) is None


def test_out_of_order_learning_links_to_the_later_fact():
    # The agent learns where the user lives now, then later hears where they lived before.
    st = Store()
    pune = st.add_fact(fact("lives_in", "pune", "2025-01-03", recorded_at="2025-01-10"))
    delhi = st.add_fact(fact("lives_in", "delhi", "2023-03-01", recorded_at="2025-02-01"))
    assert st.superseded_by(delhi) == [pune]
    assert st.valid_to(delhi) == "2025-01-03T00:00"
    assert st.valid_to(pune) is None


def test_bitemporal_belief_depends_on_what_was_known():
    st = Store()
    b = st.add_fact(fact("lives_in", "bengaluru", "2024-01-14"))
    p = st.add_fact(fact("lives_in", "pune", "2025-01-03", recorded_at="2025-01-10"))
    # True in March 2025, as the agent knew it in December 2024: it had not heard of the move yet.
    assert st.facts_as_of("2025-03-01", known_at="2024-12-31") == [b]
    assert st.valid_to(b, known_at="2024-12-31") is None
    # As known in March 2025: Pune, and Bengaluru ended when the move happened.
    assert st.facts_as_of("2025-03-01", known_at="2025-03-01") == [p]
    assert st.valid_to(b, known_at="2025-03-01") == "2025-01-03T00:00"
    # Looking back: in June 2024 the user lived in Bengaluru, whatever is known now.
    assert st.facts_as_of("2024-06-01") == [b]
    # A supersession edge recorded after known_at is ignored when following the chain.
    assert st.latest(b, known_at="2024-12-31") == b
    assert st.latest(b, known_at="2025-02-01") == p


def test_explicit_valid_to_ends_a_fact():
    st = Store()
    f = st.add_fact(fact("job_title", "barista", "2022-01-01", valid_to="2023-06-30"))
    assert st.facts_as_of("2023-01-01") == [f]
    assert st.facts_as_of("2023-07-01") == []


def test_history_is_ordered_with_intervals():
    st = Store()
    st.add_fact(fact("lives_in", "pune", "2025-01-03"))
    st.add_fact(fact("lives_in", "bengaluru", "2024-01-14", recorded_at="2025-02-01"))
    h = st.history("user", "lives_in")
    assert [(vf[:10], vt[:10] if vt else None) for _, vf, vt in h] == [("2024-01-14", "2025-01-03"), ("2025-01-03", None)]


def test_neighbours_capped_and_hubs_skipped():
    st = Store()
    a = st.add_fact(fact("has_pet", "mango", "2024-06-09", exclusive=False))
    st.add_fact(fact("breed", "beagle", "2024-06-09", subject="mango"))
    st.add_fact(fact("age", "2 months", "2024-06-09", subject="mango"))
    st.add_fact(fact("likes", "carrots", "2024-07-01", subject="mango", exclusive=False))
    assert len(st.neighbours(a, cap=2)) == 2  # capped per entity
    # 'user' has 1 fact, 'mango' has 4: with max_degree=3, mango is a hub and not expanded through.
    assert st.neighbours(a, cap=5, max_degree=3) == []


def test_bm25_and_vectors(embedder):
    from recallgraph.ingest import chunk_sessions

    st = Store()
    from recallgraph.ingest import build_sessions

    sessions, _ = build_sessions(
        [[{"role": "user", "content": "My beagle Mango loves carrots"}], [{"role": "user", "content": "Tax forms are due in April"}]],
        ["2024-01-01", "2024-02-01"],
    )
    chunks = chunk_sessions(sessions)
    st.add_chunks(chunks, embedder.embed([c.text for c in chunks]))
    assert st.chunk(st.bm25_chunks("what does my beagle eat", 5)[0][0]).turn_id == "S01.1"
    assert st.chunk(st.dense_chunks(embedder.embed(["beagle Mango carrots"])[0], 1)[0][0]).turn_id == "S01.1"
    assert st.bm25_chunks("the a of", 5) == []  # stopwords only: no query


def test_restated_value_is_closed_by_the_next_change():
    # A -> A -> B on an exclusive relation: both A facts end when B starts, not only the second.
    st = Store()
    a1 = st.add_fact(fact("lives_in", "bengaluru", "2024-01-14"))
    a2 = st.add_fact(fact("lives_in", "bengaluru", "2024-06-01"))
    b = st.add_fact(fact("lives_in", "pune", "2025-01-03"))
    assert st.valid_to(a1) == st.valid_to(a2) == "2025-01-03T00:00"
    assert st.facts_as_of("2025-03-01") == [b]
    assert st.latest(a1) == b


def test_restatement_learned_out_of_order_is_closed_too():
    # The restatement arrives after the change was already known.
    st = Store()
    a1 = st.add_fact(fact("lives_in", "bengaluru", "2024-01-14"))
    b = st.add_fact(fact("lives_in", "pune", "2025-01-03"))
    a2 = st.add_fact(fact("lives_in", "bengaluru", "2024-06-01", recorded_at="2025-02-01"))
    assert st.valid_to(a2) == "2025-01-03T00:00" and st.valid_to(a1) == "2025-01-03T00:00"
    assert st.facts_as_of("2025-03-01") == [b]


def test_latest_does_not_promote_a_successor_that_is_not_valid_yet():
    # On 2025-01-10 the user says they will move to Pune on 2025-03-01.
    st = Store()
    b = st.add_fact(fact("lives_in", "bengaluru", "2024-01-14"))
    p = st.add_fact(fact("lives_in", "pune", "2025-03-01", recorded_at="2025-01-10"))
    assert st.latest(b, known_at="2025-02-01") == b  # known, but not true yet
    assert st.latest(b, known_at="2025-03-02") == p
    assert st.latest(b, known_at="2025-02-01", valid_at="2025-03-02") == p
    assert st.facts_as_of("2025-02-01", known_at="2025-02-01") == [b]


def test_date_filter_applies_before_the_top_k_cut(embedder):
    from recallgraph.ingest import build_sessions, chunk_sessions

    sessions, _ = build_sessions(
        [[{"role": "user", "content": "my beagle Mango eats carrots"}], [{"role": "user", "content": "beagle Mango carrots beagle"}]],
        ["2024-01-01", "2024-02-01"],
    )
    st = Store()
    chunks = chunk_sessions(sessions)
    st.add_chunks(chunks, embedder.embed([c.text for c in chunks]))
    q = embedder.embed(["beagle Mango carrots beagle"])[0]
    assert st.chunk(st.dense_chunks(q, 1)[0][0]).turn_id == "S02.1"  # the later turn is the closer one
    # asked in January, the only candidate is the January turn, even with k = 1
    assert [st.chunk(i).turn_id for i, _ in st.dense_chunks(q, 1, "2024-01-31T23:59")] == ["S01.1"]
    assert [st.chunk(i).turn_id for i, _ in st.bm25_chunks("beagle carrots", 1, "2024-01-31T23:59")] == ["S01.1"]


def test_expansion_cap_counts_only_facts_known_at_query_time():
    st = Store()
    a = st.add_fact(fact("has_pet", "mango", "2024-06-09", exclusive=False))
    old = st.add_fact(fact("breed", "beagle", "2024-06-09", subject="mango"))
    st.add_fact(fact("age", "2 years", "2025-06-09", subject="mango"))  # learned after the question
    assert st.neighbours(a, cap=1, known_at="2024-12-31T23:59") == [old]  # the later fact does not take the slot
