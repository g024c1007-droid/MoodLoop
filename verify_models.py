from pathlib import Path
import json
import pandas as pd
from src.random_forest_model import train_random_forest
from src.kmeans_model import train_kmeans

if __name__ == '__main__':
    records = pd.read_csv(Path(__file__).resolve().parent / 'data/demo_mood_records.csv')
    rf = train_random_forest(records)
    km = train_kmeans(records)
    assert rf.success and km.success
    print(json.dumps({'records':len(records),'random_forest':rf.metrics,'confusion':rf.confusion.tolist(),'kmeans':{'clusters':km.cluster_count,'silhouette':km.silhouette}},ensure_ascii=False,indent=2))
