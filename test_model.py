import pytest
import pickle
import numpy as np
import os
from sklearn.datasets import load_iris
from train_model import load_data, train_model


class TestDataLoading:
    
    def test_data_shape(self):
        X, y, _, _ = load_data()
        assert X.shape == (150, 4)
        assert y.shape == (150,)
    
    def test_feature_names(self):
        _, _, features, _ = load_data()
        assert len(features) == 4
    
    def test_target_names(self):
        _, _, _, targets = load_data()
        assert len(targets) == 3


class TestModelTraining:
    
    @pytest.fixture
    def model(self):
        X, y, _, _ = load_data()
        return train_model(X, y)
    
    def test_predictions(self, model):
        X, _, _, _ = load_data()
        predictions = model.predict(X)
        assert len(predictions) == 150
    
    def test_valid_classes(self, model):
        X, _, _, _ = load_data()
        predictions = model.predict(X)
        assert all(p in [0, 1, 2] for p in predictions)
    
    def test_accuracy(self, model):
        X, y, _, _ = load_data()
        accuracy = np.mean(model.predict(X) == y)
        assert accuracy > 0.9
    
    def test_probabilities(self, model):
        X, _, _, _ = load_data()
        probas = model.predict_proba(X[:5])
        assert probas.shape == (5, 3)


class TestPredictions:
    
    @pytest.fixture
    def model(self):
        X, y, _, _ = load_data()
        return train_model(X, y)
    
    def test_setosa(self, model):
        features = [[5.0, 3.5, 1.4, 0.2]]
        assert model.predict(features)[0] == 0
    
    def test_virginica(self, model):
        features = [[6.5, 3.0, 5.5, 2.0]]
        assert model.predict(features)[0] == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
```

---

## 4. `requirements.txt`
```
scikit-learn>=1.3.0
streamlit>=1.28.0
numpy>=1.24.0
pytest>=7.4.0