from __future__ import annotations

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def movies_per_category(category_df: DataFrame, film_category_df: DataFrame) -> DataFrame:
    """Number of movies in each category (descending)."""
    return (
        film_category_df
        .join(F.broadcast(category_df.select("category_id", F.col("name").alias("category"))), on="category_id", how="inner")
        .groupBy("category")
        .agg(F.countDistinct("film_id").alias("movie_count"))
        .orderBy(F.col("movie_count").desc(), F.col("category").asc())
    )


def top_10_actors_by_rentals(actor_df: DataFrame, film_actor_df: DataFrame, inventory_df: DataFrame, rental_df: DataFrame) -> DataFrame:
    """Top 10 actors by number of rentals of movies they've appeared in."""
    return (
        rental_df
        .join(inventory_df.select("inventory_id", "film_id"), on="inventory_id", how="inner")
        .join(film_actor_df.select("film_id", "actor_id"), on="film_id", how="inner")
        .join(F.broadcast(actor_df.select("actor_id", "first_name", "last_name")), on="actor_id", how="inner")
        .groupBy("actor_id", "first_name", "last_name")
        .agg(F.count(F.lit(1)).alias("rental_count"))
        .orderBy(F.col("rental_count").desc(), F.col("last_name").asc(), F.col("first_name").asc())
        .limit(10)
    )


def category_with_most_spend(category_df: DataFrame, film_category_df: DataFrame, inventory_df: DataFrame, rental_df: DataFrame, payment_df: DataFrame) -> DataFrame:
    """Category of movies with the highest total payment amount."""
    payments_with_rental = payment_df.filter(F.col("rental_id").isNotNull())

    by_category = (
        payments_with_rental
        .join(rental_df.select("rental_id", "inventory_id"), on="rental_id", how="inner")
        .join(inventory_df.select("inventory_id", "film_id"), on="inventory_id", how="inner")
        .join(film_category_df.select("film_id", "category_id"), on="film_id", how="inner")
        .join(F.broadcast(category_df.select("category_id", F.col("name").alias("category"))), on="category_id", how="inner")
        .groupBy("category")
        .agg(F.sum(F.col("amount")).alias("total_amount"))
        .orderBy(F.col("total_amount").desc(), F.col("category").asc())
    )

    return by_category.limit(1)


def movies_not_in_inventory(film_df: DataFrame, inventory_df: DataFrame) -> DataFrame:
    """Movies (titles) that have no rows in inventory."""
    inventory_film_ids = inventory_df.select("film_id").distinct()
    return (
        film_df
        .join(inventory_film_ids, on="film_id", how="left_anti")
        .select(F.col("title").alias("movie_title"))
        .orderBy(F.col("movie_title").asc())
    )


def top_actors_in_children_category(actor_df: DataFrame, film_actor_df: DataFrame, film_category_df: DataFrame, category_df: DataFrame) -> DataFrame:
    """Top 3 actors (with ties) by number of distinct films in the 'Children' category."""
    children_category_ids = (
        category_df
        .filter(F.col("name") == F.lit("Children"))
        .select("category_id")
        .distinct()
    )

    children_films = (
        film_category_df
        .join(F.broadcast(children_category_ids), on="category_id", how="inner")
        .select("film_id")
        .distinct()
    )

    counts = (
        film_actor_df
        .join(children_films, on="film_id", how="inner")
        .groupBy("actor_id")
        .agg(F.countDistinct("film_id").alias("children_film_count"))
        .join(F.broadcast(actor_df.select("actor_id", "first_name", "last_name")), on="actor_id", how="inner")
        .select("actor_id", "first_name", "last_name", "children_film_count")
    )

    w = Window.orderBy(F.col("children_film_count").desc(), F.col("last_name").asc(), F.col("first_name").asc())
    ranked = counts.withColumn("rank", F.dense_rank().over(w))

    return (
        ranked
        .filter(F.col("rank") <= F.lit(3))
        .drop("rank")
        .orderBy(F.col("children_film_count").desc(), F.col("last_name").asc(), F.col("first_name").asc())
    )


def city_customer_activity_counts(city_df: DataFrame, address_df: DataFrame, customer_df: DataFrame) -> DataFrame:
    """Cities with counts of active and inactive customers. Sorted by inactive desc."""

    customers_w_city = (
        customer_df
        .join(address_df.select("address_id", "city_id"), on="address_id", how="inner")
        .join(city_df.select("city_id", F.col("city").alias("city_name")), on="city_id", how="inner")
    )

    active_expr = F.when(F.col("active") == F.lit(1), F.lit(1)).otherwise(F.lit(0))
    inactive_expr = F.when(F.col("active") == F.lit(1), F.lit(0)).otherwise(F.lit(1))

    return (
        customers_w_city
        .groupBy("city_name")
        .agg(
            F.sum(active_expr).cast("long").alias("active_customers"),
            F.sum(inactive_expr).cast("long").alias("inactive_customers"),
        )
        .orderBy(F.col("inactive_customers").desc(), F.col("city_name").asc())
    )


def _top_category_by_total_rental_hours_per_city(
    *,
    city_filter: Column,
    city_df: DataFrame,
    address_df: DataFrame,
    customer_df: DataFrame,
    rental_df: DataFrame,
    inventory_df: DataFrame,
    film_category_df: DataFrame,
    category_df: DataFrame,
) -> DataFrame:
    """For each city, find the category with the highest total rental hours.

    - Rental hours are computed as (return_date - rental_date) in hours.
    - Only rentals with a non-null return_date are counted.
    - If multiple categories tie for the top, all are returned.
    """

    rentals = (
        rental_df
        .filter(F.col("return_date").isNotNull())
        .select("rental_id", "rental_date", "return_date", "inventory_id", "customer_id")
        .withColumn(
            "rental_hours",
            (F.col("return_date").cast("long") - F.col("rental_date").cast("long")) / F.lit(3600.0),
        )
        .filter(F.col("rental_hours").isNotNull())
    )

    city_dim = city_df.select("city_id", F.col("city").alias("city_name"))

    joined = (
        rentals
        .join(customer_df.select("customer_id", "address_id"), on="customer_id", how="inner")
        .join(address_df.select("address_id", "city_id"), on="address_id", how="inner")
        .join(city_dim, on="city_id", how="inner")
        .join(inventory_df.select("inventory_id", "film_id"), on="inventory_id", how="inner")
        .join(film_category_df.select("film_id", "category_id"), on="film_id", how="inner")
        .join(category_df.select("category_id", F.col("name").alias("category")), on="category_id", how="inner")
    )

    agg = (
        joined
        .groupBy("city_name", "category")
        .agg(F.sum(F.col("rental_hours")).alias("total_rental_hours"))
    )

    w = Window.partitionBy("city_name").orderBy(F.col("total_rental_hours").desc())

    top_per_city = (
        agg
        .withColumn("rank", F.dense_rank().over(w))
        .filter(F.col("rank") == F.lit(1))
        .drop("rank")
    )

    return (
        top_per_city
        .filter(city_filter)
        .orderBy(F.col("city_name").asc(), F.col("category").asc())
    )


def top_category_by_rental_hours_cities_starting_with_a(
    city_df: DataFrame,
    address_df: DataFrame,
    customer_df: DataFrame,
    rental_df: DataFrame,
    inventory_df: DataFrame,
    film_category_df: DataFrame,
    category_df: DataFrame,
) -> DataFrame:
    return _top_category_by_total_rental_hours_per_city(
        city_filter=F.lower(F.col("city_name")).startswith("a"),
        city_df=city_df,
        address_df=address_df,
        customer_df=customer_df,
        rental_df=rental_df,
        inventory_df=inventory_df,
        film_category_df=film_category_df,
        category_df=category_df,
    )


def top_category_by_rental_hours_cities_with_dash(
    city_df: DataFrame,
    address_df: DataFrame,
    customer_df: DataFrame,
    rental_df: DataFrame,
    inventory_df: DataFrame,
    film_category_df: DataFrame,
    category_df: DataFrame,
) -> DataFrame:
    return _top_category_by_total_rental_hours_per_city(
        city_filter=F.col("city_name").contains("-"),
        city_df=city_df,
        address_df=address_df,
        customer_df=customer_df,
        rental_df=rental_df,
        inventory_df=inventory_df,
        film_category_df=film_category_df,
        category_df=category_df,
    )
