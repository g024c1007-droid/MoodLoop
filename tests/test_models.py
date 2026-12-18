from src.demo_data_generator import generate_demo_data
from src.feature_engineering import get_feature_matrix, prepare_model_dataframe
from src.kmeans_model import train_kmeans
from src.random_forest_model import train_random_forest


def test_random_forest_can_train_and_predict():
    df = generate_demo_data(120)
    result = train_random_forest(df)
    assert result.success
    model_df = prepare_model_dataframe(df)
    prediction = result.pipeline.predict(get_feature_matrix(model_df).head(3))
    probability = result.pipeline.predict_proba(get_feature_matrix(model_df).head(3))
    assert len(prediction) == 3
    assert probability.shape[0] == 3


def test_kmeans_returns_cluster_labels():
    df = generate_demo_data(120)
    result = train_kmeans(df)
    assert result.success
    assert result.labels is not None
    assert len(result.labels) == len(df)


def test_random_forest_handles_insufficient_data():
    df = generate_demo_data(5)
    result = train_random_forest(df)
    assert not result.success


def test_kmeans_handles_insufficient_data():
    df = generate_demo_data(5)
    result = train_kmeans(df)
    assert not result.success
