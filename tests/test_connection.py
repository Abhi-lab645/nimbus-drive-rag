from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from api.main import create_app


def test_web_and_saved_local_connection(tmp_path, monkeypatch):
    monkeypatch.setenv('STATE_DIR', str(tmp_path))
    client = TestClient(create_app())
    assert client.get('/').status_code == 200
    assert client.get('/assets/app.js').status_code == 200
    assert client.get('/connection').json()['mode'] == 'local'
    assert client.post('/connection', json={'mode': 'local'}).status_code == 200
    assert (tmp_path / 'connection.json').stat().st_mode & 0o777 == 0o600
    assert TestClient(create_app()).get('/connection').json()['mode'] == 'local'


def test_drive_credentials_and_failed_connection(tmp_path, monkeypatch):
    monkeypatch.setenv('STATE_DIR', str(tmp_path))
    client = TestClient(create_app())
    bad = client.post('/connection', json={'mode': 'gdrive', 'folder_id': 'https://evil.example/a'})
    assert bad.status_code == 422
    bad = client.post('/connection', json={'mode': 'gdrive', 'folder_id': 'folder123', 'service_account': {'type': 'authorized_user'}})
    assert bad.status_code == 422
    assert client.get('/connection').json()['mode'] == 'local'
    assert not (tmp_path / 'connection.json').exists()


def test_valid_drive_persists_and_restores(tmp_path, monkeypatch):
    monkeypatch.setenv('STATE_DIR', str(tmp_path))
    import api.connection as connection
    factory = MagicMock()
    factory.return_value.list_files.return_value = []
    monkeypatch.setattr(connection, 'drive_connector', factory)
    client = TestClient(create_app())
    secret = {'type': 'service_account', 'client_email': 'sample@example.iam.gserviceaccount.com', 'private_key': 'secret'}
    body = {'mode': 'gdrive', 'folder_id': 'https://drive.google.com/drive/folders/folder123?usp=sharing', 'service_account': secret}
    response = client.post('/connection', json=body)
    assert response.status_code == 200, response.text
    assert response.json()['folder_id'] == 'folder123'
    assert 'secret' not in response.text
    assert client.get('/health').json()['source'] == 'gdrive'
    restored = TestClient(create_app()).get('/connection').json()
    assert restored['mode'] == 'gdrive'
    assert restored['service_account_email'] == secret['client_email']
    factory.return_value.list_files.side_effect = RuntimeError('failed')
    assert client.post('/connection', json={**body, 'folder_id': 'otherfolder'}).status_code == 502
    assert client.get('/connection').json()['folder_id'] == 'folder123'


def test_invalid_credentials_are_not_echoed(tmp_path, monkeypatch):
    monkeypatch.setenv('STATE_DIR', str(tmp_path))
    client = TestClient(create_app())
    reply = client.post('/connection', json={'mode': 'gdrive', 'folder_id': 'folder123',
                        'service_account': {'private_key': 'PRIVATE-KEY-CONTENT'}})
    assert reply.status_code == 422
    assert 'PRIVATE-KEY-CONTENT' not in reply.text


def test_environment_retains_matching_saved_credential(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv('STATE_DIR', str(tmp_path))
    monkeypatch.setenv('SOURCE_MODE', 'gdrive')
    monkeypatch.setenv('DRIVE_FOLDER_ID', 'folder123')
    (tmp_path / 'connection.json').write_text(json.dumps({
        'mode': 'gdrive', 'folder_id': 'folder123',
        'service_account': {'client_email': 'reader@example.com'},
    }))
    client = TestClient(create_app())
    assert client.get('/connection').json()['service_account_email'] == 'reader@example.com'
    monkeypatch.setenv('DRIVE_FOLDER_ID', 'differentfolder')
    assert TestClient(create_app()).get('/connection').json()['service_account_email'] == ''
