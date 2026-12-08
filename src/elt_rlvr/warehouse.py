"""Destination adapters and a narrow SQL boundary shared by all rollouts."""
from __future__ import annotations

import os
import threading
import uuid
from abc import ABC, abstractmethod

import pandas as pd
import sqlglot
from sqlglot import exp

from .task import identifier


def validate_sql(sql: str, dialect: str) -> str:
    if not isinstance(sql, str) or len(sql) > 100_000:
        raise ValueError("SQL must be a string under 100KB")
    statements = sqlglot.parse(sql, read=dialect)
    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Exactly one SQL statement is required")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Create, exp.Insert)):
        raise ValueError("Only SELECT, CREATE TABLE/VIEW AS SELECT and INSERT are allowed")
    if isinstance(tree, exp.Create):
        if str(tree.args.get("kind", "")).upper() not in ("TABLE", "VIEW"):
            raise ValueError("Only tables and views can be created")
        if not isinstance(tree.expression, (exp.Select, exp.Union)):
            raise ValueError("CREATE must contain a SELECT")
        if tree.args.get("properties"):
            raise ValueError("CREATE storage and permission properties are disabled")
    for table in tree.find_all(exp.Table):
        if table.catalog or table.db or not isinstance(table.this, exp.Identifier):
            raise ValueError("Only unqualified tables in the rollout namespace are accessible")
        identifier(table.name)
    forbidden = (exp.Command, exp.Into, exp.Copy, exp.Grant, exp.Drop, exp.Alter)
    if any(isinstance(node, forbidden) for node in tree.walk()):
        raise ValueError("Disallowed SQL operation")
    # Unknown/UDF calls are not allowed; builtin parsers are permitted except
    # file/network/system/session entry points. No arbitrary Python/shell tool.
    safe_anonymous = {"IFF", "IFNULL", "NVL", "DATEADD", "DATEDIFF", "TO_DATE",
                      "TRY_TO_DATE", "TRY_TO_NUMBER", "TO_NUMBER", "COUNT_IF",
                      "LISTAGG", "REGEXP_SUBSTR", "REGEXP_REPLACE", "SPLIT_PART"}
    for node in tree.find_all(exp.Func):
        if isinstance(node.parent, exp.Dot):
            raise ValueError("Qualified or user-defined functions are disabled")
        if isinstance(node, exp.Anonymous) and node.name.upper() not in safe_anonymous:
            raise ValueError("Unapproved function")
        fname = node.sql_name().upper()
        if any(term in fname for term in ("READ_", "SCAN", "HTTP", "EXTERNAL", "SYSTEM", "SECRET")):
            raise ValueError("External-access SQL functions are disabled")
    return tree.sql(dialect=dialect)


class Warehouse(ABC):
    dialect: str
    namespace: str

    @abstractmethod
    def load(self, table: str, frame: pd.DataFrame) -> None: ...

    @abstractmethod
    def execute(self, sql: str) -> list[dict]: ...

    @abstractmethod
    def fetch(self, table: str) -> pd.DataFrame: ...

    @abstractmethod
    def close(self) -> None: ...


class DuckDBWarehouse(Warehouse):
    dialect = "duckdb"

    def __init__(self):
        import duckdb
        self.namespace = "elt_" + uuid.uuid4().hex
        # Separate in-memory database per rollout, not just a different table prefix.
        self.connection = duckdb.connect(":memory:", config={"enable_external_access": "false"})
        self.connection.execute("SET threads=1")
        self.connection.execute("SET memory_limit='512MB'")
        self.closed = False

    def load(self, table, frame):
        identifier(table)
        self.connection.register("_broker_input", frame)
        try:
            self.connection.execute(f'CREATE OR REPLACE TABLE "{table}" AS SELECT * FROM _broker_input')
        finally:
            self.connection.unregister("_broker_input")

    def execute(self, sql):
        statement = validate_sql(sql, self.dialect)
        timer = threading.Timer(30, self.connection.interrupt)
        timer.daemon = True
        timer.start()
        try:
            result = self.connection.execute(statement)
            columns = [d[0] for d in result.description]
            return [dict(zip(columns, row)) for row in result.fetchmany(100)]
        finally:
            timer.cancel()

    def fetch(self, table):
        return self.connection.execute(f'SELECT * FROM "{identifier(table)}"').fetchdf()

    def close(self):
        if not self.closed:
            self.connection.close()
            self.closed = True


class SnowflakeWarehouse(Warehouse):
    dialect = "snowflake"

    def __init__(self):
        import snowflake.connector
        required = ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD",
                    "SNOWFLAKE_DATABASE", "SNOWFLAKE_WAREHOUSE", "SNOWFLAKE_ROLE")
        missing = [key for key in required if not os.environ.get(key)]
        if missing:
            raise RuntimeError("Missing environment variables: " + ", ".join(missing))
        self.namespace = "ELT_RLVR_" + uuid.uuid4().hex.upper()
        self.connection = snowflake.connector.connect(
            account=os.environ[required[0]], user=os.environ[required[1]],
            password=os.environ[required[2]], database=os.environ[required[3]],
            warehouse=os.environ[required[4]], role=os.environ[required[5]],
            session_parameters={"STATEMENT_TIMEOUT_IN_SECONDS": 60,
                                "LOCK_TIMEOUT": 15, "QUERY_TAG": self.namespace})
        self.closed = False
        with self.connection.cursor() as cursor:
            cursor.execute(f'CREATE SCHEMA "{self.namespace}"')
            cursor.execute(f'USE SCHEMA "{self.namespace}"')

    def load(self, table, frame):
        from snowflake.connector.pandas_tools import write_pandas
        table = identifier(table).upper()
        frame = frame.copy()
        frame.columns = [identifier(str(c)).upper() for c in frame.columns]
        success, _, rows, _ = write_pandas(self.connection, frame, table,
                                         auto_create_table=True, overwrite=True)
        if not success or rows != len(frame):
            raise RuntimeError("Warehouse load did not complete")

    def execute(self, sql):
        with self.connection.cursor() as cursor:
            cursor.execute(validate_sql(sql, self.dialect))
            columns = [d[0] for d in cursor.description] if cursor.description else []
            return [dict(zip(columns, row)) for row in cursor.fetchmany(100)] if columns else []

    def fetch(self, table):
        with self.connection.cursor() as cursor:
            cursor.execute(f'SELECT * FROM "{identifier(table).upper()}"')
            return pd.DataFrame(cursor.fetchall(), columns=[d[0] for d in cursor.description])

    def close(self):
        if not self.closed:
            try:
                with self.connection.cursor() as cursor:
                    cursor.execute(f'DROP SCHEMA IF EXISTS "{self.namespace}" CASCADE')
            finally:
                self.connection.close()
                self.closed = True


def warehouse_factory(destination):
    if destination == "duckdb":
        return DuckDBWarehouse
    if destination == "snowflake":
        return SnowflakeWarehouse
    if destination == "motherduck":
        from .motherduck_warehouse import MotherDuckWarehouse
        return MotherDuckWarehouse
    raise ValueError("Unknown warehouse destination")


def check_warehouse_credentials(destination, *, environ=None):
    environ = os.environ if environ is None else environ
    if destination == "motherduck":
        from .motherduck_warehouse import read_credentials
        read_credentials(environ=environ)
    elif destination == "snowflake":
        required = ("SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD",
                    "SNOWFLAKE_DATABASE", "SNOWFLAKE_WAREHOUSE", "SNOWFLAKE_ROLE")
        missing = [key for key in required if not environ.get(key)]
        if missing:
            raise RuntimeError("Missing environment variables: " + ", ".join(missing))
    elif destination != "duckdb":
        raise ValueError("Unknown warehouse destination")
