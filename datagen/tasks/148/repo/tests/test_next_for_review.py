import pytest

from redpen.review import ReviewDesk


def words(n, prefix="w"):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_punctuation_is_tokenized_before_scoring():
    desk = ReviewDesk()
    desk.add("s1", "src", "Hello, world!", "hello , world !")
    desk.add("s2", "src", "good morning", "good evening")
    tickets = desk.next_for_review(2)
    assert [t.seg_id for t in tickets] == ["s2", "s1"]
    # s2: p1 = 1/2, smoothed p2 = (0+1)/(1+1), p3 = p4 = (0+1)/(0+1) -> (1/4) ** (1/4)
    assert tickets[0].bleu == pytest.approx(0.25 ** 0.25)
    assert tickets[0].weight == pytest.approx(2 ** 0.5 - 1)
    assert tickets[1].bleu == 1.0
    assert tickets[1].weight == 0.0


def test_ticket_carries_smoothed_sentence_bleu_and_weight():
    desk = ReviewDesk()
    desk.add("only", "src", "the cat sat on the mat", "a cat sat on the mat")
    [ticket] = desk.next_for_review(5)
    # p1 = 5/6, smoothed p2 = 5/6, p3 = 4/5, p4 = 3/4 -> (5/12) ** (1/4); 6 reference tokens
    assert ticket.seg_id == "only"
    assert ticket.bleu == pytest.approx((5 / 12) ** 0.25)
    assert ticket.weight == pytest.approx((1 - (5 / 12) ** 0.25) * 6 ** 0.5)


def test_longer_references_make_equally_bad_segments_more_urgent():
    desk = ReviewDesk()
    desk.add("a1", "src", "xx yy", "one two three four")
    desk.add("b2", "src", "zz", words(16))
    desk.add("c3", "src", "the cat sat on the mat", "a cat sat on the mat")
    tickets = desk.next_for_review(3)
    assert [t.seg_id for t in tickets] == ["b2", "a1", "c3"]
    assert [t.weight for t in tickets[:2]] == pytest.approx([4.0, 2.0])


def test_length_weight_stops_growing_past_the_cap():
    desk = ReviewDesk()
    desk.add("r", "src", "nothing", words(24))
    desk.add("q", "src", "nothing", words(40))
    desk.add("p", "src", "nothing", words(30))
    tickets = desk.next_for_review(3)
    assert [t.seg_id for t in tickets] == ["p", "q", "r"]
    assert [t.weight for t in tickets] == pytest.approx([5.0, 5.0, 24 ** 0.5])


def test_equal_urgency_is_ordered_by_segment_id():
    desk = ReviewDesk()
    for seg_id in ["seg-c", "seg-a", "seg-b"]:
        desk.add(seg_id, "src", "a cat", "the dog")
    assert [t.seg_id for t in desk.next_for_review(2)] == ["seg-a", "seg-b"]


def test_reviewed_segments_are_skipped_and_k_caps_the_result():
    desk = ReviewDesk()
    desk.add("a1", "src", "xx yy", "one two three four")
    desk.add("b2", "src", "zz", words(16))
    desk.add("c3", "src", "the cat sat on the mat", "a cat sat on the mat")
    desk.mark_reviewed("b2")
    assert [t.seg_id for t in desk.next_for_review(1)] == ["a1"]
    assert [t.seg_id for t in desk.next_for_review(10)] == ["a1", "c3"]
    desk.mark_reviewed("a1")
    desk.mark_reviewed("c3")
    assert desk.next_for_review(3) == []


def test_non_positive_k_is_rejected():
    desk = ReviewDesk()
    desk.add("a1", "src", "xx", "yy")
    with pytest.raises(ValueError):
        desk.next_for_review(0)
