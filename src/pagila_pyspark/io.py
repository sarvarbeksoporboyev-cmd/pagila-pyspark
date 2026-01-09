from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

from pyspark.sql import DataFrame, SparkSession


@dataclass(frozen=True)
class PgConfig:
    """PostgreSQL JDBC connection config."""

    host: str
    port: int
    database: str
    user: str
    password: str
    sslmode: Optional[str] = None

    @property
    def jdbc_url(self) -> str:
        base = f"jdbc:postgresql://{self.host}:{self.port}/{self.database}"
        if self.sslmode:
            return f"{base}?sslmode={self.sslmode}"
        return base

    @property
    def properties(self) -> Dict[str, str]:
        return {
            "user": self.user,
            "password": self.password,
            "driver": "org.postgresql.Driver",
        }

    @staticmethod
    def from_env(prefix: str = "PG_") -> "PgConfig":
        """Build PgConfig from environment variables.

        Expected environment variables (with defaults):
          - PG_HOST (default: localhost)
          - PG_PORT (default: 5432)
          - PG_DB   (default: pagila)
          - PG_USER (default: postgres)
          - PG_PASSWORD (default: postgres)
          - PG_SSLMODE (optional)
        """

        host = os.getenv(f"{prefix}HOST", "localhost")
        port = int(os.getenv(f"{prefix}PORT", "5432"))
        db = os.getenv(f"{prefix}DB", "pagila")
        user = os.getenv(f"{prefix}USER", "postgres")
        pwd = os.getenv(f"{prefix}PASSWORD", "postgres")
        sslmode = os.getenv(f"{prefix}SSLMODE")
        return PgConfig(host=host, port=port, database=db, user=user, password=pwd, sslmode=sslmode)


class TableLoader:
    """Loads Postgres tables into Spark DataFrames (with a simple cache).

    Notes:
      - Uses Spark's JDBC reader with a `dbtable` reference (no SQL query strings).
      - The cache is keyed by table name and selected columns.
    """

    def __init__(self, spark: SparkSession, pg: PgConfig, schema: str = "public"):
        self.spark = spark
        self.pg = pg
        self.schema = schema
        self._cache: Dict[Tuple[str, Tuple[str, ...] | None], DataFrame] = {}

    def load(self, table: str, columns: Optional[Iterable[str]] = None) -> DataFrame:
        cols_key: Tuple[str, ...] | None
        if columns is None:
            cols_key = None
        else:
            cols_key = tuple(columns)

        cache_key = (table, cols_key)
        if cache_key in self._cache:
            return self._cache[cache_key]

        df = self.spark.read.jdbc(
            url=self.pg.jdbc_url,
            table=f"{self.schema}.{table}",
            properties=self.pg.properties,
        )

        if columns is not None:
            df = df.select(*list(columns))

        self._cache[cache_key] = df
        return df
