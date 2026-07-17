import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# ---------------------------------------------------------
# PAGE SETUP
# ---------------------------------------------------------
st.set_page_config(
    page_title="NYC Yellow Taxi Dashboard",
    page_icon="🚕",
    layout="wide"
)

px.defaults.template = "plotly_white"

st.title("🚕 NYC Yellow Taxi Analytics Dashboard")
st.write(
    "This interactive dashboard explores when, where, and how passengers used "
    "New York City Yellow Taxis in January 2026."
)

# ---------------------------------------------------------
# LOAD AND PREPARE DATA
# ---------------------------------------------------------
@st.cache_data(show_spinner="Loading and preparing the taxi data...")
def load_data():
    # These names must exactly match the files in the same folder as app.py
    taxi = pd.read_parquet("yellow_tripdata_2026-01.parquet")
    zones = pd.read_csv("taxi_zone_lookup.csv")

    columns_to_keep = [
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "passenger_count",
        "trip_distance",
        "PULocationID",
        "DOLocationID",
        "payment_type",
        "fare_amount",
        "tip_amount",
        "tolls_amount",
        "total_amount",
    ]
    taxi = taxi[columns_to_keep].copy()

    # Convert date and time columns
    taxi["tpep_pickup_datetime"] = pd.to_datetime(
        taxi["tpep_pickup_datetime"]
    )
    taxi["tpep_dropoff_datetime"] = pd.to_datetime(
        taxi["tpep_dropoff_datetime"]
    )

    # Keep only January 2026 pickups
    taxi = taxi[
        taxi["tpep_pickup_datetime"].between(
            "2026-01-01",
            "2026-02-01",
            inclusive="left"
        )
    ].copy()

    # Create useful variables
    taxi["duration_minutes"] = (
        taxi["tpep_dropoff_datetime"]
        - taxi["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60

    taxi["pickup_hour"] = taxi["tpep_pickup_datetime"].dt.hour
    taxi["day_name"] = taxi["tpep_pickup_datetime"].dt.day_name()
    taxi["pickup_date"] = taxi["tpep_pickup_datetime"].dt.date
    taxi["is_weekend"] = (
        taxi["tpep_pickup_datetime"].dt.dayofweek >= 5
    )

    # Remove implausible records
    taxi = taxi[
        taxi["trip_distance"].between(0.1, 50)
        & taxi["duration_minutes"].between(1, 180)
        & taxi["fare_amount"].between(0, 300)
        & taxi["total_amount"].between(0, 500)
    ].copy()

    taxi["average_speed_mph"] = (
        taxi["trip_distance"] / taxi["duration_minutes"] * 60
    )

    taxi["tip_percentage"] = np.where(
        taxi["fare_amount"] > 0,
        taxi["tip_amount"] / taxi["fare_amount"] * 100,
        np.nan
    )

    def classify_time_of_day(hour):
        if 5 <= hour < 12:
            return "Morning"
        elif 12 <= hour < 17:
            return "Afternoon"
        elif 17 <= hour < 21:
            return "Evening"
        else:
            return "Night"

    taxi["time_of_day"] = taxi["pickup_hour"].apply(
        classify_time_of_day
    )

    payment_labels = {
        0: "Flex Fare",
        1: "Credit card",
        2: "Cash",
        3: "No charge",
        4: "Dispute",
        5: "Unknown",
        6: "Voided trip",
    }

    taxi["payment_method"] = (
        taxi["payment_type"]
        .map(payment_labels)
        .fillna("Other")
    )

    # Add pickup-zone and drop-off-zone names
    pickup_zones = zones.rename(
        columns={
            "LocationID": "PULocationID",
            "Borough": "pickup_borough",
            "Zone": "pickup_zone",
            "service_zone": "pickup_service_zone",
        }
    )

    dropoff_zones = zones.rename(
        columns={
            "LocationID": "DOLocationID",
            "Borough": "dropoff_borough",
            "Zone": "dropoff_zone",
            "service_zone": "dropoff_service_zone",
        }
    )

    taxi = taxi.merge(
        pickup_zones,
        on="PULocationID",
        how="left"
    )

    taxi = taxi.merge(
        dropoff_zones,
        on="DOLocationID",
        how="left"
    )

    return taxi


taxi = load_data()

day_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

time_order = [
    "Morning",
    "Afternoon",
    "Evening",
    "Night",
]

# ---------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------
st.sidebar.header("Filter Taxi Trips 🔍")

selected_days = st.sidebar.multiselect(
    "Select day(s) of the week:",
    options=day_order,
    default=day_order
)

selected_hours = st.sidebar.slider(
    "Select pickup-hour range:",
    min_value=0,
    max_value=23,
    value=(0, 23)
)

payment_options = sorted(
    taxi["payment_method"].dropna().unique().tolist()
)

selected_payments = st.sidebar.multiselect(
    "Select payment method(s):",
    options=payment_options,
    default=payment_options
)

filtered = taxi[
    taxi["day_name"].isin(selected_days)
    & taxi["pickup_hour"].between(
        selected_hours[0],
        selected_hours[1]
    )
    & taxi["payment_method"].isin(selected_payments)
].copy()

if filtered.empty:
    st.warning(
        "No trips match the selected filters. "
        "Please choose more days, hours, or payment methods."
    )
    st.stop()

# ---------------------------------------------------------
# SAMPLE DATA AND METRICS
# ---------------------------------------------------------
st.header("Sample of Filtered Taxi Data")

preview_columns = [
    "tpep_pickup_datetime",
    "pickup_zone",
    "dropoff_zone",
    "trip_distance",
    "duration_minutes",
    "fare_amount",
    "payment_method",
    "tip_amount",
]

st.dataframe(
    filtered[preview_columns].head(),
    use_container_width=True
)

number_of_trips = len(filtered)
average_distance = filtered["trip_distance"].mean()
average_duration = filtered["duration_minutes"].mean()
average_total = filtered["total_amount"].mean()

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Number of Trips",
    f"{number_of_trips:,}"
)
metric2.metric(
    "Average Distance",
    f"{average_distance:.2f} miles"
)
metric3.metric(
    "Average Duration",
    f"{average_duration:.2f} min"
)
metric4.metric(
    "Average Total Amount",
    f"${average_total:.2f}"
)

st.divider()

# ---------------------------------------------------------
# QUESTION 1
# ---------------------------------------------------------
st.header(
    "1. How Does Taxi Demand Vary by Hour and Day of the Week?"
)

date_hour_demand = (
    filtered
    .groupby(
        ["pickup_date", "day_name", "pickup_hour"],
        observed=True
    )
    .size()
    .reset_index(name="number_of_trips")
)

heatmap_data = (
    date_hour_demand
    .groupby(
        ["day_name", "pickup_hour"],
        observed=True,
        as_index=False
    )
    .agg(
        average_trips=("number_of_trips", "mean")
    )
)

heatmap_pivot = (
    heatmap_data
    .pivot(
        index="day_name",
        columns="pickup_hour",
        values="average_trips"
    )
    .reindex(day_order)
)

fig1 = px.imshow(
    heatmap_pivot,
    aspect="auto",
    text_auto=".0f",
    title="Average Taxi Demand by Day of Week and Pickup Hour",
    labels={
        "x": "Pickup hour",
        "y": "Day of week",
        "color": "Average trips",
    },
    color_continuous_scale=px.colors.sequential.Blues
)

fig1.update_xaxes(tickmode="linear", dtick=1)
st.plotly_chart(fig1, use_container_width=True)

st.info(
    "Taxi demand is generally lowest during the early morning "
    "and rises through the afternoon and evening."
)

# ---------------------------------------------------------
# QUESTIONS 2 AND 3
# ---------------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader(
        "2. Which Days Have the Highest Average Daily Demand?"
    )

    trips_per_date = (
        filtered
        .groupby(
            ["pickup_date", "day_name"],
            observed=True
        )
        .size()
        .reset_index(name="number_of_trips")
    )

    average_trips_by_day = (
        trips_per_date
        .groupby("day_name", observed=True)
        .agg(
            average_daily_trips=("number_of_trips", "mean"),
            standard_error=("number_of_trips", "sem"),
        )
        .reindex(day_order)
        .reset_index()
    )

    fig2 = px.bar(
        average_trips_by_day,
        x="day_name",
        y="average_daily_trips",
        error_y="standard_error",
        title="Average Daily Taxi Demand by Day of Week",
        labels={
            "day_name": "Day of week",
            "average_daily_trips": "Average trips per day",
        },
    )

    st.plotly_chart(fig2, use_container_width=True)

with right:
    st.subheader(
        "3. How Do Weekday and Weekend Hourly Patterns Differ?"
    )

    filtered["day_type"] = np.where(
        filtered["is_weekend"],
        "Weekend",
        "Weekday"
    )

    date_hour_trips = (
        filtered
        .groupby(
            ["pickup_date", "pickup_hour", "day_type"],
            observed=True
        )
        .size()
        .reset_index(name="number_of_trips")
    )

    hour_day_type = (
        date_hour_trips
        .groupby(
            ["pickup_hour", "day_type"],
            as_index=False,
            observed=True
        )
        .agg(
            average_trips=("number_of_trips", "mean")
        )
    )

    fig3 = px.line(
        hour_day_type,
        x="pickup_hour",
        y="average_trips",
        color="day_type",
        markers=True,
        title="Average Hourly Demand: Weekdays vs Weekends",
        labels={
            "pickup_hour": "Pickup hour",
            "average_trips": "Average number of trips",
            "day_type": "Day type",
        },
    )

    fig3.update_xaxes(tickmode="linear", dtick=1)
    st.plotly_chart(fig3, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# QUESTION 4
# ---------------------------------------------------------
st.header("4. Which Pickup-to-Drop-off Routes Are Most Common?")

route_data = filtered.dropna(
    subset=["pickup_zone", "dropoff_zone"]
)

top_routes = (
    route_data
    .groupby(
        ["pickup_zone", "dropoff_zone"],
        observed=True
    )
    .size()
    .reset_index(name="number_of_trips")
    .query("pickup_zone != dropoff_zone")
    .nlargest(15, "number_of_trips")
    .sort_values("number_of_trips")
)

top_routes["route"] = (
    top_routes["pickup_zone"]
    + " → "
    + top_routes["dropoff_zone"]
)

fig4 = px.bar(
    top_routes,
    x="number_of_trips",
    y="route",
    orientation="h",
    title="15 Most Common Yellow-Taxi Routes",
    labels={
        "number_of_trips": "Number of trips",
        "route": "Route",
    },
)

st.plotly_chart(fig4, use_container_width=True)

# ---------------------------------------------------------
# QUESTIONS 5 AND 6
# ---------------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader(
        "5. How Are Yellow Taxi Trip Distances Distributed?"
    )

    distance_limit = filtered["trip_distance"].quantile(0.99)

    distance_plot_data = filtered[
        filtered["trip_distance"] <= distance_limit
    ]

    fig5 = px.histogram(
        distance_plot_data,
        x="trip_distance",
        nbins=60,
        title="Trip Distance Distribution – Central 99% of Trips",
        labels={
            "trip_distance": "Trip distance (miles)",
            "count": "Number of trips",
        },
    )

    fig5.add_vline(
        x=filtered["trip_distance"].median(),
        line_dash="dash",
        annotation_text="Median",
    )

    st.plotly_chart(fig5, use_container_width=True)

with right:
    st.subheader(
        "6. How Does Average Trip Duration Vary by Time of Day?"
    )

    daily_duration = (
        filtered
        .groupby(
            ["pickup_date", "time_of_day"],
            observed=True
        )
        .agg(
            mean_daily_duration=("duration_minutes", "mean")
        )
        .reset_index()
    )

    duration_summary = (
        daily_duration
        .groupby("time_of_day", observed=True)
        .agg(
            mean_duration=("mean_daily_duration", "mean"),
            standard_error=("mean_daily_duration", "sem"),
        )
        .reindex(time_order)
        .reset_index()
    )

    duration_summary["ci_95"] = (
        1.96 * duration_summary["standard_error"]
    )

    fig6 = px.bar(
        duration_summary,
        x="time_of_day",
        y="mean_duration",
        error_y="ci_95",
        text="mean_duration",
        category_orders={"time_of_day": time_order},
        title="Average Trip Duration by Time of Day",
        labels={
            "time_of_day": "Time of day",
            "mean_duration": "Average duration (minutes)",
        },
    )

    fig6.update_traces(
        texttemplate="%{text:.2f}",
        textposition="outside"
    )

    st.plotly_chart(fig6, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# QUESTION 7
# ---------------------------------------------------------
st.header(
    "7. What Is the Relationship Between Trip Distance and Fare?"
)

fare_distance_data = filtered[
    filtered["trip_distance"].between(0.1, 30)
    & filtered["fare_amount"].between(0, 150)
].copy()

sample_size = min(30000, len(fare_distance_data))

fare_distance_sample = fare_distance_data.sample(
    n=sample_size,
    random_state=42
)

fig7 = px.scatter(
    fare_distance_sample,
    x="trip_distance",
    y="fare_amount",
    opacity=0.25,
    title="Relationship Between Trip Distance and Fare Amount",
    labels={
        "trip_distance": "Trip distance (miles)",
        "fare_amount": "Fare amount (USD)",
    },
)

st.plotly_chart(fig7, use_container_width=True)

correlation = (
    fare_distance_data[
        ["trip_distance", "fare_amount"]
    ]
    .corr()
    .loc["trip_distance", "fare_amount"]
)

st.caption(
    f"Correlation between trip distance and fare amount: "
    f"{correlation:.2f}"
)

# ---------------------------------------------------------
# QUESTIONS 8 AND 9
# ---------------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader(
        "8. During Which Hours Is Implied Average Speed Lowest?"
    )

    speed_data = filtered[
        filtered["average_speed_mph"].between(1, 50)
    ]

    hourly_speed = (
        speed_data
        .groupby("pickup_hour", as_index=False)
        .agg(
            median_speed_mph=("average_speed_mph", "median")
        )
    )

    fig8 = px.line(
        hourly_speed,
        x="pickup_hour",
        y="median_speed_mph",
        markers=True,
        title="Median Implied Trip Speed by Pickup Hour",
        labels={
            "pickup_hour": "Pickup hour",
            "median_speed_mph": "Median implied speed (mph)",
        },
    )

    fig8.update_xaxes(
        tickmode="linear",
        dtick=1,
        range=[0, 23]
    )

    fig8.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig8, use_container_width=True)

with right:
    st.subheader("9. How Do Passengers Pay for Taxi Trips?")

    payment_summary = (
        filtered
        .groupby("payment_method", observed=True)
        .size()
        .reset_index(name="number_of_trips")
    )

    payment_summary["percentage"] = (
        payment_summary["number_of_trips"]
        / payment_summary["number_of_trips"].sum()
        * 100
    )

    payment_summary = payment_summary.sort_values(
        "percentage",
        ascending=True
    )

    fig9 = px.bar(
        payment_summary,
        x="percentage",
        y="payment_method",
        orientation="h",
        text="percentage",
        title="Share of Trips by Recorded Payment Method",
        labels={
            "percentage": "Share of trips (%)",
            "payment_method": "Payment method",
        },
    )

    fig9.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    st.plotly_chart(fig9, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# QUESTION 10
# ---------------------------------------------------------
st.header(
    "10. How Does Credit-Card Tipping Vary by Time of Day?"
)

credit_card_trips = filtered[
    (filtered["payment_method"] == "Credit card")
    & filtered["fare_amount"].gt(0)
    & filtered["tip_percentage"].between(0, 100)
].copy()

tip_summary = (
    credit_card_trips
    .groupby("time_of_day", observed=True)
    .agg(
        median_tip_percentage=("tip_percentage", "median"),
        positive_tip_rate=(
            "tip_amount",
            lambda x: (x > 0).mean() * 100
        ),
        number_of_trips=("tip_amount", "size"),
    )
    .reindex(time_order)
    .reset_index()
)

fig10 = px.bar(
    tip_summary,
    x="time_of_day",
    y="median_tip_percentage",
    category_orders={"time_of_day": time_order},
    text="median_tip_percentage",
    title="Median Credit-Card Tip Percentage by Time of Day",
    labels={
        "time_of_day": "Time of day",
        "median_tip_percentage": "Median tip percentage (%)",
    },
)

fig10.update_traces(
    texttemplate="%{text:.1f}%",
    textposition="outside",
    cliponaxis=False
)

maximum_tip = tip_summary["median_tip_percentage"].max()

if pd.notna(maximum_tip):
    fig10.update_yaxes(range=[0, maximum_tip + 5])

st.plotly_chart(fig10, use_container_width=True)

st.dataframe(
    tip_summary,
    use_container_width=True,
    hide_index=True
)

st.success(
    "Use the filters in the left sidebar to update all ten "
    "visualizations."
)
