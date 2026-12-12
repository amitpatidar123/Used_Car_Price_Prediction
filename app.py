
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import random

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Used Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Used Car Price Prediction")
st.markdown("### Machine Learning Model Testing Dashboard")

st.write(
    "Enter car specifications manually or generate random inputs "
    "to test your trained Machine Learning model."
)

# =====================================================
# 2. LOAD MODEL AND FEATURES
# =====================================================

@st.cache_resource
def load_model():

    model = joblib.load("used_car_price_model.pkl")
    features = joblib.load("used_car_features.pkl")

    return model, features


try:
    ml_model, feature_names = load_model()

except FileNotFoundError:
    st.error("Model files not found!")
    st.info(
        "Please place used_car_price_model.pkl and "
        "used_car_features.pkl in the project folder."
    )
    st.stop()


# =====================================================
# 3. LOAD AND PREPROCESS DATASET FOR DROPDOWNS
# =====================================================

@st.cache_data
def load_dataset():

    df = pd.read_csv("used_cars.csv")

    # Clean mileage and price
    df["milage"] = df["milage"].astype(str).str.replace(
        r"[^0-9]", "", regex=True
    )

    df["milage"] = pd.to_numeric(
        df["milage"], errors="coerce"
    )

    df["price"] = df["price"].astype(str).str.replace(
        r"[^0-9]", "", regex=True
    )

    df["price"] = pd.to_numeric(
        df["price"], errors="coerce"
    )

    df = df.dropna(subset=["price"]).copy()

    # Remove price outliers (same as notebook)
    low = df["price"].quantile(0.01)
    high = df["price"].quantile(0.99)

    df = df[
        (df["price"] >= low) &
        (df["price"] <= high)
    ].copy()

    # Simplify transmission
    def simple_transmission(text):

        text = str(text).lower()

        if (
            "a/t" in text
            or "automatic" in text
            or "cvt" in text
        ):
            return "Automatic"

        elif "m/t" in text or "manual" in text:
            return "Manual"

        else:
            return "Other"

    df["transmission"] = df["transmission"].apply(
        simple_transmission
    )

    # Keep top 25 brands, top 50 models, top 5 fuel types
    def keep_top(column, how_many):

        top_values = (
            df[column]
            .value_counts()
            .head(how_many)
            .index
        )

        df[column] = df[column].where(
            df[column].isin(top_values),
            "Other"
        )

    keep_top("brand", 25)
    keep_top("model", 50)
    keep_top("fuel_type", 5)

    return df


try:
    df = load_dataset()

except FileNotFoundError:
    st.error("used_cars.csv not found in project folder!")
    st.stop()


# =====================================================
# 4. CREATE BRAND-MODEL RELATIONSHIP
# =====================================================

brand_model_map = (
    df.groupby("brand")["model"]
    .unique()
    .to_dict()
)

# All categories from the preprocessed dataset
brands = sorted(df["brand"].unique().tolist())

fuels = sorted(df["fuel_type"].unique().tolist())

transmissions = sorted(
    df["transmission"].unique().tolist()
)

# Only categories that the trained model knows
model_categories = sorted(df["model"].unique().tolist())


# =====================================================
# 5. SESSION STATE DEFAULTS
# =====================================================

defaults = {
    "car_age": 5,
    "milage": 50000,
    "horsepower": 200.0,
    "engine_size": 2.5,
    "selected_brand": brands[0],
    "selected_model": model_categories[0],
    "fuel_type": fuels[0],
    "transmission": transmissions[0],
    "accident": 0,
    "clean_title": 1
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 6. RANDOM INPUT GENERATOR
# =====================================================

def random_car():

    selected_brand = random.choice(brands)

    available_models = list(
        brand_model_map.get(selected_brand, [])
    )

    available_models = sorted(
        set(available_models)
    )

    # Generate random values
    st.session_state.car_age = random.randint(1, 20)

    st.session_state.milage = random.randint(
        5000, 200000
    )

    st.session_state.horsepower = float(
        random.randint(100, 500)
    )

    st.session_state.engine_size = round(
        random.uniform(1.0, 6.5), 1
    )

    st.session_state.selected_brand = selected_brand

    st.session_state.selected_model = random.choice(
        available_models
    )

    st.session_state.fuel_type = random.choice(fuels)

    st.session_state.transmission = random.choice(
        transmissions
    )

    st.session_state.accident = random.choice([0, 1])

    st.session_state.clean_title = random.choice([0, 1])

    st.session_state.previous_brand = selected_brand


# =====================================================
# 7. SIDEBAR
# =====================================================

st.sidebar.title("🧪 Testing Controls")

st.sidebar.markdown("---")

if st.sidebar.button(
    "🎲 Generate Random Car",
    use_container_width=True
):

    random_car()

    st.rerun()


if st.sidebar.button(
    "🔄 Reset Inputs",
    use_container_width=True
):

    for key in defaults:
        st.session_state.pop(key, None)

    st.session_state.pop("previous_brand", None)

    st.rerun()


st.sidebar.markdown("---")

st.sidebar.info(
    "Generate random specifications or enter your "
    "own car details to test the prediction model."
)


# =====================================================
# 8. BRAND SELECTION
# =====================================================

st.subheader("🚘 Select Car Brand")

brand = st.selectbox(
    "Car Brand",
    brands,
    key="selected_brand"
)


# =====================================================
# 9. DYNAMIC MODEL DROPDOWN
# =====================================================

available_models = list(
    brand_model_map.get(brand, [])
)

available_models = sorted(
    set(available_models)
)

# Reset selected model if the brand changes
if st.session_state.get("previous_brand") != brand:

    if (
        st.session_state.get("selected_model")
        not in available_models
    ):

        st.session_state.selected_model = available_models[0]

    st.session_state.previous_brand = brand


st.caption(
    f"Showing {len(available_models)} models available for {brand}."
)


# =====================================================
# 10. CAR INPUT FORM
# =====================================================

st.subheader("📝 Enter Car Specifications")

with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3)

    # ---------------- COLUMN 1 ----------------

    with col1:

        st.markdown("#### 🔧 Engine Details")

        car_age = st.number_input(
            "Car Age (Years)",
            min_value=0,
            max_value=60,
            step=1,
            key="car_age"
        )

        milage = st.number_input(
            "Mileage (Miles)",
            min_value=0,
            max_value=1000000,
            step=1000,
            key="milage"
        )

        horsepower = st.number_input(
            "Horsepower (HP)",
            min_value=0.0,
            max_value=2000.0,
            step=5.0,
            key="horsepower"
        )

        engine_size = st.number_input(
            "Engine Size (L)",
            min_value=0.0,
            max_value=20.0,
            step=0.1,
            key="engine_size"
        )

    # ---------------- COLUMN 2 ----------------

    with col2:

        st.markdown("#### 🚗 Car Information")

        # Dynamic model dropdown
        model_name = st.selectbox(
            "Car Model",
            available_models,
            key="selected_model"
        )

        fuel_type = st.selectbox(
            "Fuel Type",
            fuels,
            key="fuel_type"
        )

        transmission = st.selectbox(
            "Transmission",
            transmissions,
            key="transmission"
        )

    # ---------------- COLUMN 3 ----------------

    with col3:

        st.markdown("#### 📋 Additional Details")

        accident = st.selectbox(
            "Accident History",
            [0, 1],
            format_func=lambda x: (
                "Yes" if x == 1 else "No"
            ),
            key="accident"
        )

        clean_title = st.selectbox(
            "Clean Title",
            [0, 1],
            format_func=lambda x: (
                "Yes" if x == 1 else "No"
            ),
            key="clean_title"
        )

        st.markdown("---")

        st.write("**Selected Vehicle**")

        st.info(f"{brand} {model_name}")

    predict_button = st.form_submit_button(
        "🔍 Predict Car Price",
        use_container_width=True,
        type="primary"
    )


# =====================================================
# 11. PREPARE MODEL INPUT
# =====================================================

if predict_button:

    input_data = {

        "car_age": car_age,

        "milage": milage,

        "horsepower": horsepower,

        "engine_size": engine_size,

        "accident_flag": accident,

        "clean_title_flag": clean_title
    }

    # Initialize all features with zero
    final_input = {
        feature: 0
        for feature in feature_names
    }

    # Add numerical values
    for key, value in input_data.items():

        if key in final_input:

            final_input[key] = value

    # Categorical features
    categories = {

        "brand": brand,

        "model": model_name,

        "fuel_type": fuel_type,

        "transmission": transmission
    }

    # One-hot encoding
    for category, value in categories.items():

        column_name = f"{category}_{value}"

        if column_name in final_input:

            final_input[column_name] = 1

    input_df = pd.DataFrame(
        [final_input],
        columns=feature_names
    )


    # =================================================
    # 12. PREDICTION
    # =================================================

    try:

        log_prediction = ml_model.predict(input_df)[0]

        # Convert log(price) back to original price
        predicted_price = np.exp(log_prediction)

        st.divider()

        st.subheader("🎯 Prediction Result")

        st.metric(
            label="Estimated Used Car Price",
            value=f"${predicted_price:,.2f}"
        )

        st.success(
            "Price prediction generated successfully!"
        )


        # =============================================
        # 13. INPUT SUMMARY
        # =============================================

        st.divider()

        st.subheader("📊 Car Information Summary")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.markdown("#### 🚘 Vehicle Details")

            st.write(f"**Brand:** {brand}")

            st.write(f"**Model:** {model_name}")

            st.write(f"**Car Age:** {car_age} Years")

            st.write(f"**Mileage:** {milage:,} Miles")

            st.write(f"**Horsepower:** {horsepower} HP")

            st.write(f"**Engine Size:** {engine_size} L")

            st.write(f"**Fuel Type:** {fuel_type}")

            st.write(f"**Transmission:** {transmission}")

            st.write(
                f"**Accident History:** "
                f"{'Yes' if accident else 'No'}"
            )

            st.write(
                f"**Clean Title:** "
                f"{'Yes' if clean_title else 'No'}"
            )

        with result_col2:

            st.markdown("#### 💰 Prediction Details")

            st.metric(
                "Predicted Price",
                f"${predicted_price:,.2f}"
            )

            st.metric(
                "Log Price",
                f"{log_prediction:.4f}"
            )


        # =============================================
        # 14. MODEL INPUT FEATURES
        # =============================================

        with st.expander(
            "🔍 View Encoded Model Input"
        ):

            st.dataframe(
                input_df,
                use_container_width=True
            )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# =====================================================
# 15. MODEL INFORMATION
# =====================================================

with st.expander("ℹ️ About This Model"):

    st.write("""
    **Used Car Price Prediction Model**

    This application uses your trained machine learning model.

    Features used:

    - Car Age
    - Mileage
    - Horsepower
    - Engine Size
    - Accident History
    - Clean Title
    - Brand
    - Model
    - Fuel Type
    - Transmission

    The model predicts log(price), which is converted
    back into the original price using NumPy exp().
    """)

    st.write(
        f"Total model features: {len(feature_names)}"
    )


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.markdown(
    "<center>🚗 Used Car Price Prediction | "
    "Machine Learning Project</center>",
    unsafe_allow_html=True
)
