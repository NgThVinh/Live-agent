from src.config.scribe import PersistentSettings


def test_persistent_settings_defaults() -> None:
    s = PersistentSettings(_env_file=None)
    assert s.DIR == "data/persistent"
    assert s.QUEUE_CAPACITY == 1024
    assert s.BATCH_SIZE == 50
    assert s.BATCH_INTERVAL_MS == 250


def test_persistent_settings_env_override(monkeypatch: object) -> None:
    import os
    os.environ["PERSISTENT_DIR"] = "/tmp/custom-persistent"
    os.environ["PERSISTENT_QUEUE_CAPACITY"] = "64"
    s = PersistentSettings(_env_file=None)
    assert s.DIR == "/tmp/custom-persistent"
    assert s.QUEUE_CAPACITY == 64
    del os.environ["PERSISTENT_DIR"]
    del os.environ["PERSISTENT_QUEUE_CAPACITY"]