from unittest.mock import Mock
import pytest
import dashboard.cache as cache

@pytest.fixture
def mocked(monkeypatch):
    signature = Mock(return_value=('version-a',))
    verify = Mock()
    load = Mock(return_value={'summary': {'test_metrics': {'RMSE': 304.89}}})
    monkeypatch.setattr(cache, 'get_evaluation_signatures', signature)
    monkeypatch.setattr(cache, 'verify_integrity_manifest', verify)
    monkeypatch.setattr(cache, 'load_evaluation_data', load)
    cache._cached_evaluation_data.clear()
    yield signature, verify, load
    cache._cached_evaluation_data.clear()

def test_cache_reuses_evaluation(mocked):
    _, verify, load = mocked
    assert cache.get_evaluation_data() == cache.get_evaluation_data()
    load.assert_called_once_with()
    assert verify.call_count == 2

def test_changed_signature_reloads(mocked):
    signature, _, load = mocked
    cache.get_evaluation_data()
    signature.return_value = ('version-b',)
    cache.get_evaluation_data()
    assert load.call_count == 2

def test_verification_failure_blocks_cached_result(mocked):
    _, verify, load = mocked
    cache.get_evaluation_data()
    verify.side_effect = ValueError('Integrity failure')
    with pytest.raises(ValueError, match='Integrity failure'):
        cache.get_evaluation_data()
    load.assert_called_once()

def test_missing_artifact(mocked):
    signature, verify, load = mocked
    signature.side_effect = FileNotFoundError('Missing artifact')
    with pytest.raises(FileNotFoundError):
        cache.get_evaluation_data()
    verify.assert_not_called()
    load.assert_not_called()

def test_loader_failure_propagates(mocked):
    _, _, load = mocked
    load.side_effect = ValueError('Invalid evaluation')
    with pytest.raises(ValueError, match='Invalid evaluation'):
        cache.get_evaluation_data()

def test_change_during_loading_rejected(mocked):
    signature, _, _ = mocked
    signature.side_effect = [('version-a',), ('version-b',)]
    with pytest.raises(ValueError, match='changed during loading'):
        cache.get_evaluation_data()

def test_cached_data_is_copied(mocked):
    first = cache.get_evaluation_data()
    first['summary']['test_metrics']['RMSE'] = 999
    assert cache.get_evaluation_data()['summary']['test_metrics']['RMSE'] == 304.89
