from src.random_forest_model import prediction_result_message


def test_prediction_class_zero_display_message():
    assert prediction_result_message(0) == "低気分になる可能性は低いと予測されました"


def test_prediction_class_one_display_message():
    assert prediction_result_message(1) == "低気分になる可能性があると予測されました"
