"""Local source configuration and private, atomic credential persistence."""
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

import embedding
from api.store import Store
from connectors import DRIVE_SCOPE, DriveConnector, LocalConnector

ROOT = Path(__file__).resolve().parents[1]


class ConnectionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    mode: Literal['local', 'gdrive']
    folder_id: str = Field(default='', max_length=500)
    service_account: dict | None = None

    @field_validator('folder_id')
    @classmethod
    def folder(cls, value):
        value = value.strip()
        if value.startswith('https://'):
            url = urlparse(value)
            if url.hostname != 'drive.google.com':
                raise ValueError('Paste a Google Drive folder URL or its folder ID.')
            match = re.search(r'/folders/([\w-]+)', url.path)
            if not match:
                raise ValueError('Use the URL of a Drive folder.')
            value = match[1]
        if value and not re.fullmatch(r'[\w-]+', value, re.ASCII):
            raise ValueError('Invalid Drive folder ID.')
        return value

    @field_validator('service_account')
    @classmethod
    def account(cls, value):
        if value is not None and (value.get('type') != 'service_account'
                                  or not value.get('client_email') or not value.get('private_key')):
            raise ValueError('Choose the service-account JSON key downloaded from Google Cloud.')
        return value


def drive_connector(folder_id, info):
    if info is None:
        return DriveConnector(folder_id)
    from google.oauth2.service_account import Credentials
    from googleapiclient.discovery import build

    # Always exchange credentials with Google's token service.
    info = {**info, 'token_uri': 'https://oauth2.googleapis.com/token'}
    credentials = Credentials.from_service_account_info(info, scopes=[DRIVE_SCOPE])
    service = build('drive', 'v3', credentials=credentials, cache_discovery=False)
    return DriveConnector(folder_id, service=service)


@dataclass(frozen=True)
class SourceContext:
    mode: str
    factory: object
    store: Store
    cache_key: str
    folder_id: str = ''
    account: dict | None = None

    def public(self):
        return {
            'mode': self.mode, 'folder_id': self.folder_id,
            'service_account_email': (self.account or {}).get('client_email', ''),
            'credential_configured': self.account is not None or bool(os.getenv('GOOGLE_APPLICATION_CREDENTIALS')),
            'models': {'embedding': embedding.EMBED_MODEL, 'chat': embedding.CHAT_MODEL},
        }


class Connections:
    def __init__(self, *, connector_factory=None, store=None, mode=None):
        self.directory = Path(os.getenv('STATE_DIR', ROOT / '.state'))
        self.config_path = self.directory / 'connection.json'
        config = {}
        overridden = connector_factory is not None or store is not None or mode is not None
        if not overridden and self.config_path.exists():
            config = json.loads(self.config_path.read_text())
        folder_id = os.getenv('DRIVE_FOLDER_ID', config.get('folder_id', '')).strip()
        mode = mode or os.getenv('SOURCE_MODE') or config.get('mode') or ('gdrive' if folder_id else 'local')
        account = config.get('service_account') if mode == 'gdrive' and folder_id == config.get('folder_id') else None
        self.current = self.context(mode, folder_id, account, connector_factory, store)

    def context(self, mode, folder_id='', account=None, factory=None, store=None):
        if mode not in ('local', 'gdrive'):
            raise ValueError('Set SOURCE_MODE to local or gdrive')
        root = Path(os.getenv('LOCAL_SOURCE_DIR', ROOT / 'nimbus_sample_data/drive_upload')).resolve()
        if mode == 'gdrive' and not folder_id and factory is None:
            raise ValueError('Set DRIVE_FOLDER_ID when SOURCE_MODE=gdrive')
        identity = (account or {}).get('client_email', os.getenv('GOOGLE_APPLICATION_CREDENTIALS', 'ADC'))
        namespace = f'{folder_id}:{identity}' if mode == 'gdrive' else str(root)
        key = hashlib.sha256(f'{mode}:{namespace}'.encode()).hexdigest()[:24]
        if factory is None:
            factory = (lambda: drive_connector(folder_id, account)) if mode == 'gdrive' else (lambda: LocalConnector(root))
        return SourceContext(mode, factory, store or Store(self.directory / f'{key}.sqlite3'), key, folder_id, account)

    def connect(self, request):
        if request.mode == 'gdrive' and not request.folder_id:
            raise ValueError('Enter a Drive folder URL or ID.')
        account = request.service_account
        if request.mode == 'gdrive' and account is None:
            account = self.current.account
        proposed = self.context(request.mode, request.folder_id, account)
        proposed.factory().list_files()  # Verify the complete inventory before replacing a working source.
        payload = {'mode': request.mode, 'folder_id': request.folder_id, 'service_account': account}
        self.directory.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix='connection-', dir=self.directory)
        try:
            with os.fdopen(descriptor, 'w') as stream:
                os.fchmod(stream.fileno(), 0o600)
                json.dump(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.config_path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        self.current = proposed
        return proposed.public()
