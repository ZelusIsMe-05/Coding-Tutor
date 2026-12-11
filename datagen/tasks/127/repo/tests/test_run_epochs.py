import pytest

from sortilege.perceptron import EpochReport, Example, Perceptron, run_epochs

FILMS = [Example("Great film", "pos"), Example("Awful film", "neg")]


def test_training_stops_after_the_first_clean_epoch():
    model = Perceptron(["neg", "pos"])
    reports = run_epochs(model, FILMS)
    assert reports == [EpochReport(1, 2, 2), EpochReport(2, 2, 0)]


def test_texts_without_features_are_skipped():
    model = Perceptron(["neg", "pos"])
    examples = [("Great film", "pos"), ("and the of", "neg"), ("Awful film", "neg")]
    assert run_epochs(model, examples) == [EpochReport(1, 2, 2), EpochReport(2, 2, 0)]


def test_every_bag_carries_the_shared_bias_feature():
    # With the bias feature, the update made for "good" already makes "fine" look positive.
    model = Perceptron(["neg", "pos"])
    reports = run_epochs(model, [("good", "pos"), ("fine", "pos")])
    assert reports == [EpochReport(1, 2, 1), EpochReport(2, 2, 0)]


def test_history_records_each_epoch_once_and_numbering_continues():
    model = Perceptron(["neg", "pos"])
    first = run_epochs(model, FILMS, max_epochs=1)
    second = run_epochs(model, FILMS)
    assert first == [EpochReport(1, 2, 2)]
    assert second == [EpochReport(2, 2, 0)]
    assert model.history == [EpochReport(1, 2, 2), EpochReport(2, 2, 0)]


def test_each_mistake_updates_the_model_once():
    model = Perceptron(["neg", "pos"])
    run_epochs(model, FILMS)
    assert model.updates == 2
    assert model.weights["pos"]["great"] == 1
    assert model.weights["neg"]["awful"] == 1


def test_bad_requests_raise_value_error_and_leave_the_model_untouched():
    model = Perceptron(["neg", "pos"])
    with pytest.raises(ValueError):
        run_epochs(model, FILMS, max_epochs=0)
    with pytest.raises(ValueError):
        run_epochs(model, [("the of and", "pos"), ("", "neg")])
    assert model.history == []
    assert model.updates == 0
