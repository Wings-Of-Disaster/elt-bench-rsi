"""Host-side extraction broker. The agent selects sources, never addresses/credentials."""
from __future__ import annotations

import io
import os
import time
from urllib.parse import urlparse

import pandas as pd


class SourceBroker:
    def __init__(self, sources: dict[str, dict]):
        self.sources = sources
        self._cache: dict[str, pd.DataFrame] = {}

    def extract(self, source_id: str) -> pd.DataFrame:
        if source_id not in self.sources:
            raise ValueError("Unknown source ID")
        if source_id not in self._cache:
            self._cache[source_id] = self._extract(self.sources[source_id])
        return self._cache[source_id].copy(deep=True)

    def _extract(self, spec):
        kind, options, table = spec["kind"], spec.get("options", {}), spec["table"]
        if kind == "fixture":
            return pd.DataFrame(spec["rows"])
        if kind == "postgres":
            import psycopg
            from psycopg import sql
            params = {k: options[k] for k in ("host", "port", "password", "user")}
            # Published host ports allow running the trusted broker on the host.
            params["host"] = os.environ.get("ELT_POSTGRES_HOST", params["host"])
            params["port"] = int(os.environ.get("ELT_POSTGRES_PORT", params["port"]))
            with psycopg.connect(dbname=options["database"], connect_timeout=15, **params) as conn:
                conn.execute("SET statement_timeout='60000'")
                with conn.cursor() as cur:
                    cur.execute(sql.SQL("SELECT * FROM {}.{}").format(
                        sql.Identifier(options.get("schema", "public")), sql.Identifier(table)))
                    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
        if kind == "mongodb":
            from pymongo import MongoClient
            uri = os.environ.get("ELT_MONGODB_URI", options["connection_string"])
            with MongoClient(uri, serverSelectionTimeoutMS=15000,
                             connectTimeoutMS=15000, socketTimeoutMS=30000) as client:
                query = client[options["database"]][table].find({}, {"_id": 0}).max_time_ms(60000)
                return pd.DataFrame(list(query))
        if kind == "custom_api":
            import requests
            base = os.environ.get("ELT_API_URL", "http://elt-api:5005").rstrip("/")
            rows, offset, page = [], 0, 1000
            deadline = time.monotonic() + 120
            for _ in range(10000):
                if time.monotonic() > deadline:
                    raise TimeoutError("Source extraction time limit exceeded")
                response = requests.get(f"{base}/{options['task']}/{table}",
                                        params={"offset": offset, "limit": page}, timeout=30)
                response.raise_for_status()
                batch = response.json()
                if not isinstance(batch, list):
                    raise ValueError("Source API returned an invalid page")
                rows.extend(batch)
                if len(batch) < page:
                    return pd.DataFrame(rows)
                offset += page
            raise RuntimeError("Source pagination limit exceeded")
        if kind in ("flat_files", "aws_s3"):
            path = options["path"]
            if kind == "aws_s3":
                import boto3
                parsed = urlparse(path)
                client = boto3.client("s3", endpoint_url=os.environ.get("ELT_S3_ENDPOINT", options["AWS_ENDPOINT_URL"]),
                                      aws_access_key_id=options["AWS_ACCESS_KEY_ID"],
                                      aws_secret_access_key=options["AWS_SECRET_ACCESS_KEY"],
                                      region_name=options["AWS_DEFAULT_REGION"])
                contents = client.get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))["Body"].read()
            else:
                import requests
                # Fixed task-owned URL. The agent cannot supply a path or URL.
                response = requests.get(path, timeout=60)
                response.raise_for_status()
                contents = response.content
            if options.get("format") == "jsonl" or path.endswith(".jsonl"):
                return pd.read_json(io.BytesIO(contents), lines=True)
            return pd.read_csv(io.BytesIO(contents))
        raise ValueError(f"Unsupported source kind: {kind}")
