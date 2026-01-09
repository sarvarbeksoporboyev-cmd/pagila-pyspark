from __future__ import annotations

import argparse
import os

from pyspark.sql import SparkSession

from pagila_pyspark.io import PgConfig, TableLoader
from pagila_pyspark import queries


def build_spark(app_name: str = "pagila-pyspark") -> SparkSession:
    """Create a SparkSession.

    Note: For PostgreSQL JDBC, run spark-submit with the Postgres driver, e.g.:
      spark-submit --packages org.postgresql:postgresql:42.7.3 src/run_pagila.py
    """
    return SparkSession.builder.appName(app_name).getOrCreate()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pagila analytics using PySpark DataFrame API (no SQL)")

    # Connection options (defaults come from env via PgConfig.from_env)
    p.add_argument("--host", default=os.getenv("PG_HOST"))
    p.add_argument("--port", type=int, default=os.getenv("PG_PORT") or 5432)
    p.add_argument("--db", default=os.getenv("PG_DB") or "pagila")
    p.add_argument("--user", default=os.getenv("PG_USER") or "postgres")
    p.add_argument("--password", default=os.getenv("PG_PASSWORD") or "postgres")
    p.add_argument("--sslmode", default=os.getenv("PG_SSLMODE"))

    p.add_argument(
        "--task",
        default="all",
        choices=["all", "1", "2", "3", "4", "5", "6", "7a", "7dash"],
        help=(
            "Which task to run: "
            "1=movies per category; 2=top actors by rentals; 3=category by spend; "
            "4=movies not in inventory; 5=top actors in Children; 6=city active/inactive; "
            "7a=top category by rental hours for cities starting with 'a'; "
            "7dash=top category by rental hours for cities containing '-'"
        ),
    )

    p.add_argument("--show", type=int, default=50, help="How many rows to show per task")
    p.add_argument("--truncate", action="store_true", help="Truncate output columns in Spark show()")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    pg = PgConfig(
        host=args.host or "localhost",
        port=int(args.port),
        database=args.db,
        user=args.user,
        password=args.password,
        sslmode=args.sslmode,
    )

    spark = build_spark()
    loader = TableLoader(spark, pg)

    # Load only what we need (lazily cached by TableLoader)
    category_df = loader.load("category")
    film_df = loader.load("film")
    film_category_df = loader.load("film_category")

    actor_df = loader.load("actor")
    film_actor_df = loader.load("film_actor")
    inventory_df = loader.load("inventory")
    rental_df = loader.load("rental")
    payment_df = loader.load("payment")

    customer_df = loader.load("customer")
    address_df = loader.load("address")
    city_df = loader.load("city")

    def show(df, title: str) -> None:
        print("\n" + "=" * 120)
        print(title)
        print("=" * 120)
        df.show(args.show, truncate=args.truncate)

    task = args.task

    if task in ("all", "1"):
        df1 = queries.movies_per_category(category_df=category_df, film_category_df=film_category_df)
        show(df1, "1) Number of movies in each category (descending)")

    if task in ("all", "2"):
        df2 = queries.top_10_actors_by_rentals(
            actor_df=actor_df,
            film_actor_df=film_actor_df,
            inventory_df=inventory_df,
            rental_df=rental_df,
        )
        show(df2, "2) Top 10 actors whose movies were rented the most (descending)")

    if task in ("all", "3"):
        df3 = queries.category_with_most_spend(
            category_df=category_df,
            film_category_df=film_category_df,
            inventory_df=inventory_df,
            rental_df=rental_df,
            payment_df=payment_df,
        )
        show(df3, "3) Category of movies on which the most money was spent")

    if task in ("all", "4"):
        df4 = queries.movies_not_in_inventory(film_df=film_df, inventory_df=inventory_df)
        show(df4, "4) Movie titles that are NOT in inventory")

    if task in ("all", "5"):
        df5 = queries.top_actors_in_children_category(
            actor_df=actor_df,
            film_actor_df=film_actor_df,
            film_category_df=film_category_df,
            category_df=category_df,
        )
        show(df5, "5) Top 3 actors (with ties) by #films in the 'Children' category")

    if task in ("all", "6"):
        df6 = queries.city_customer_activity_counts(city_df=city_df, address_df=address_df, customer_df=customer_df)
        show(df6, "6) Cities with active and inactive customer counts (inactive desc)")

    if task in ("all", "7a"):
        df7a = queries.top_category_by_rental_hours_cities_starting_with_a(
            city_df=city_df,
            address_df=address_df,
            customer_df=customer_df,
            rental_df=rental_df,
            inventory_df=inventory_df,
            film_category_df=film_category_df,
            category_df=category_df,
        )
        show(df7a, "7a) For cities starting with 'a': category with highest total rental hours (ties included)")

    if task in ("all", "7dash"):
        df7d = queries.top_category_by_rental_hours_cities_with_dash(
            city_df=city_df,
            address_df=address_df,
            customer_df=customer_df,
            rental_df=rental_df,
            inventory_df=inventory_df,
            film_category_df=film_category_df,
            category_df=category_df,
        )
        show(df7d, "7b) For cities containing '-': category with highest total rental hours (ties included)")

    spark.stop()


if __name__ == "__main__":
    main()
