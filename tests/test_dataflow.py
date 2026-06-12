# Test suite for DataFlow
import pytest
import pandas as pd
import numpy as np

def test_data_cleaner():
    from dataflow.data_clean.cleaner import DataCleaner
    df = pd.DataFrame({'a': [1, 2, np.nan, 4], 'b': ['x', 'x', 'y', 'z']})
    cleaner = DataCleaner(df)
    cleaned = cleaner.clean()
    assert cleaned.shape[0] <= df.shape[0]

def test_summary_generator():
    from dataflow.data_explore.summary import SummaryGenerator
    df = pd.DataFrame({'a': [1, 2, 3, 4, 5]})
    gen = SummaryGenerator(df)
    summary = gen.generate()
    assert len(summary) > 0

def test_feature_scaler():
    from dataflow.feature_engineering.scaler import FeatureScaler
    df = pd.DataFrame({'a': [1, 2, 3, 4, 5]})
    scaler = FeatureScaler(df)
    scaled = scaler.standardize(['a'])
    assert scaled['a'].mean() == pytest.approx(0, abs=1e-10)

def test_pipeline():
    from dataflow.pipeline import DataPipeline
    pipeline = DataPipeline(name='Test')
    assert pipeline.name == 'Test'
    assert len(pipeline.steps) == 0
