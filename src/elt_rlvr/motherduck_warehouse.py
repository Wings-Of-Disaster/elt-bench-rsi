"""MotherDuck cloud destination with one private database per rollout."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
from urllib.parse import quote, quote_plus, urlencode
import uuid

from .warehouse import DuckDBWarehouse

PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
              "http_proxy", "https_proxy", "all_proxy")


def read_credentials(path=None, *, environ=None):
    environ = os.environ if environ is None else environ
    selected = path or environ.get("MOTHERDUCK_CREDENTIALS_FILE")
    if not selected:
        raise RuntimeError("Missing environment variable: MOTHERDUCK_CREDENTIALS_FILE")
    file = Path(selected)
    if not file.is_file() or stat.S_IMODE(file.stat().st_mode) & 0o077:
        raise ValueError("MotherDuck credentials require a private owner-only file")
    payload = json.loads(file.read_text())
    token = payload.get("access_token")
    if not isinstance(token, str) or len(token) < 16:
        raise ValueError("MotherDuck access token missing from credential file")
    return token


class MotherDuckWarehouse(DuckDBWarehouse):
    """Reuse DuckDB SQL/load boundaries, with isolated persistent cloud tables.

    The model never receives the control connection or credential file. The
    active connection attaches only its generated database. Both initialization
    and close attempt to remove that database, including ambiguous create errors.
    """
    destination = "motherduck"

    def __init__(self, *, credentials_file=None, extension_directory=None):
        import duckdb
        if any(os.environ.get(key) for key in PROXY_KEYS):
            raise RuntimeError("MotherDuck requires a child process without proxy environment variables")
        self._token = read_credentials(credentials_file)
        self.sensitive_values = (self._token, quote(self._token, safe=""), quote_plus(self._token))
        self.namespace = "elt_rlvr_" + uuid.uuid4().hex
        self.connection = self._control = None
        self.closed = False
        self._create_attempted = False
        self._connect = duckdb.connect
        self._config = {"threads": 1, "memory_limit": "512MB", "allow_unsigned_extensions": False}
        extension_directory = extension_directory or os.environ.get("MOTHERDUCK_EXTENSION_DIRECTORY")
        if extension_directory:
            self._config["extension_directory"] = str(Path(extension_directory).resolve())
        try:
            self._control = self._open()
            self._create_attempted = True
            self._control.execute(f'CREATE DATABASE "{self.namespace}"')
            self.connection = self._open(self.namespace)
        except Exception as exc:
            try:
                self.close()
            except Exception:
                raise RuntimeError(f"MotherDuck initialization failed; cleanup pending for {self.namespace}") from None
            raise RuntimeError(f"MotherDuck initialization failed ({type(exc).__name__})") from None

    def _open(self, database=""):
        options = {"motherduck_token": self._token, "saas_mode": "true"}
        if database:
            options["attach_mode"] = "single"
        # This documented token parameter stays entirely inside the host. Any
        # native error during initialization is replaced with a token-free error.
        return self._connect("md:" + database + "?" + urlencode(options), config=self._config)

    def close(self):
        if self.closed:
            return
        failure = None
        if self.connection is not None:
            try:
                self.connection.close()
            except Exception as exc:
                failure = type(exc).__name__
            finally:
                self.connection = None
        if self._create_attempted:
            try:
                if self._control is None:
                    self._control = self._open()
                try:
                    self._control.execute(f'DROP DATABASE IF EXISTS "{self.namespace}"')
                except Exception:
                    # One fresh control session also handles a broken original
                    # connection after an ambiguous server-side create result.
                    try:
                        self._control.close()
                    except Exception:
                        pass
                    self._control = self._open()
                    self._control.execute(f'DROP DATABASE IF EXISTS "{self.namespace}"')
                self._create_attempted = False
            except Exception as exc:
                failure = type(exc).__name__
        if self._control is not None:
            try:
                self._control.close()
            except Exception as exc:
                failure = failure or type(exc).__name__
            finally:
                self._control = None
        self.closed = not self._create_attempted
        if failure:
            raise RuntimeError(f"MotherDuck cleanup failed for {self.namespace} ({failure})") from None
