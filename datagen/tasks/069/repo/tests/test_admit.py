from refrain.stream import EchoFilter


def test_repeat_differing_only_in_numbers_and_case_is_turned_away():
    echo = EchoFilter(window=3)
    assert echo.admit("Disk 3 full on node 12") is True
    assert echo.admit("disk 4 FULL on node 7") is False
    assert echo.recent() == ["Disk 3 full on node 12"]


def test_line_just_above_the_repeat_threshold_is_turned_away():
    echo = EchoFilter()
    assert echo.admit("Cache miss 42") is True
    # bigram Dice of "cache miss" and "cache miss rate" is 18/23, about 0.783
    assert echo.admit("cache miss rate 7") is False


def test_line_just_below_the_repeat_threshold_is_admitted():
    echo = EchoFilter()
    assert echo.admit("low disk") is True
    # bigram Dice of "low disk" and "low disk sda" is 14/18, about 0.778
    assert echo.admit("low disk sda") is True
    assert echo.recent() == ["low disk", "low disk sda"]


def test_line_whose_copy_left_the_window_is_admitted_again():
    echo = EchoFilter(window=2)
    assert echo.admit("alpha beta gamma") is True
    assert echo.admit("queue stalled") is True
    assert echo.admit("user login failed") is True
    assert echo.admit("alpha beta gamma") is True
    assert echo.recent() == ["user login failed", "alpha beta gamma"]


def test_turned_away_lines_do_not_take_a_window_slot():
    echo = EchoFilter(window=2)
    assert echo.admit("queue stalled") is True
    assert echo.admit("Queue stalled!") is False
    assert echo.admit("user login failed") is True
    assert echo.recent() == ["queue stalled", "user login failed"]
