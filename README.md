# Pagila PySpark (no SQL)

PySpark DataFrame API solutions for the Pagila (Sakila-port) PostgreSQL demo database.

## Requirements

- Apache Spark + PySpark (e.g. Spark 3.x)
- PostgreSQL with the Pagila schema/data loaded
- PostgreSQL JDBC driver on the Spark classpath (recommended via `--packages`)

## Configure Postgres connection

You can pass connection params via CLI flags or environment variables.

Environment variables (defaults in parentheses):

- `PG_HOST` (`localhost`)
- `PG_PORT` (`5432`)
- `PG_DB` (`pagila`)
- `PG_USER` (`postgres`)
- `PG_PASSWORD` (`postgres`)
- `PG_SSLMODE` (optional)

## Run

From the repo root:

```bash
spark-submit \
  --packages org.postgresql:postgresql:42.7.3 \
  src/run_pagila.py \
  --host localhost --port 5432 --db pagila --user postgres --password postgres \
  --task all
```

Run a single task:

```bash
spark-submit \
  --packages org.postgresql:postgresql:42.7.3 \
  src/run_pagila.py --task 2
```

## Tasks implemented

1. Number of movies in each category, sorted descending.
2. 10 actors whose movies were rented the most, sorted descending.
3. Category of movies on which the most money was spent.
4. Movie titles that are not in the inventory.
5. Top 3 actors (with ties) who appeared most in movies in the `Children` category.
6. Cities with counts of active vs inactive customers, sorted by inactive descending.
7. For each city, category with highest total rental hours:
   - cities starting with letter `a` (`--task 7a`)
   - cities containing `-` (`--task 7dash`)

## Notes

- No Spark SQL is used (no `spark.sql(...)`, no temp views, no SQL strings). All logic uses the PySpark DataFrame API.
- For task 7, rental hours are computed as `(return_date - rental_date)` in hours; rentals with `return_date` NULL are excluded.
