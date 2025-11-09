# app.py

import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Hyderabad House Price Predictor", 
    page_icon="🏠", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .feature-importance {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    """Load model and encoders with caching for better performance"""
    try:
        model_artifacts = joblib.load("house_price_model.pkl")
        encoder_artifacts = joblib.load("encoders.pkl")
        return model_artifacts, encoder_artifacts
    except Exception as e:
        st.error(f"❌ Error loading model artifacts: {e}")
        return None, None

def main():
    # Header
    st.markdown('<h1 class="main-header">🏠 Hyderabad House Price Predictor</h1>', unsafe_allow_html=True)
    st.write("Estimate property prices in Hyderabad based on key features")
    
    # Load artifacts
    model_artifacts, encoder_artifacts = load_artifacts()
    
    if model_artifacts is None or encoder_artifacts is None:
        st.error("Failed to load model. Please check if the model files exist.")
        return
    
    model = model_artifacts['model']
    feature_importance = model_artifacts['feature_importance']
    
    # Create two main columns
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Property Details")
        
        # Input form
        with st.form("prediction_form"):
            location = st.selectbox(
                "📍 Location", 
                options=encoder_artifacts['location_classes'],
                help="Select the area/location in Hyderabad"
            )
            
            col1a, col1b = st.columns(2)
            with col1a:
                rate = st.number_input(
                    "💰 Rate per sqft (₹)", 
                    min_value=1000, 
                    max_value=30000, 
                    value=6000, 
                    step=100,
                    help="Current market rate per square foot"
                )
            with col1b:
                area = st.number_input(
                    "📐 Area in sqft", 
                    min_value=500, 
                    max_value=10000, 
                    value=1800, 
                    step=50,
                    help="Total built-up area"
                )
            
            col2a, col2b = st.columns(2)
            with col2a:
                status = st.selectbox(
                    "🏗️ Building Status", 
                    options=encoder_artifacts['building_status_classes'],
                    help="Construction status of the property"
                )
            with col2b:
                bhk = st.selectbox(
                    "🛏️ No. of Bedrooms (BHK)", 
                    options=[1, 2, 3, 4, 5, 6],
                    index=2,
                    help="Number of bedrooms"
                )
            
            ptype = st.selectbox(
                "🏘️ Property Type", 
                options=encoder_artifacts['property_type_classes'],
                help="Type of property"
            )
            
            submitted = st.form_submit_button("🚀 Predict Price", use_container_width=True)
    
    with col2:
        st.subheader("📊 Model Insights")
        
        # Feature importance visualization
        with st.expander("🔍 Feature Importance", expanded=True):
            fig, ax = plt.subplots(figsize=(8, 4))
            bars = ax.barh(feature_importance['feature'], feature_importance['importance'])
            ax.set_xlabel('Importance Score')
            ax.set_title('What Factors Most Influence Price?')
            
            # Add value labels on bars
            for bar in bars:
                width = bar.get_width()
                ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                       f'{width:.3f}', ha='left', va='center', fontsize=9)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        # Price calculation breakdown (simplified)
        with st.expander("🧮 Price Calculation", expanded=True):
            st.write("The price is calculated based on:")
            st.markdown("""
            - **Base Price**: Area × Rate per sqft
            - **Location Premium**: Varies by area
            - **BHK Adjustment**: More bedrooms add value  
            - **Property Type**: Apartment/Villa/etc.
            - **Building Status**: Ready vs Under Construction
            """)
    
    # Prediction logic
    if submitted:
        try:
            # Create input dataframe
            input_df = pd.DataFrame({
                'location': [location],
                'rate_persqft': [rate],
                'area_insqft': [area],
                'building_status': [status],
                'BHK': [bhk],
                'Property_Type': [ptype]
            })
            
            # Encode categorical variables
            input_df['location'] = encoder_artifacts['le_location'].transform(input_df['location'])
            input_df['building_status'] = encoder_artifacts['le_building_status'].transform(input_df['building_status'])
            input_df['Property_Type'] = encoder_artifacts['le_property_type'].transform(input_df['Property_Type'])
            
            # Predict
            predicted_price = model.predict(input_df)[0]
            
            # Calculate base price for comparison
            base_price = (area * rate) / 100000  # Convert to lakhs
            
            # Display results
            st.markdown("---")
            st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
            
            col_res1, col_res2, col_res3 = st.columns(3)
            
            with col_res1:
                st.metric(
                    label="💰 Estimated Price", 
                    value=f"₹{predicted_price:,.2f} L",
                    delta=f"{(predicted_price - base_price):+.2f}L vs base"
                )
            
            with col_res2:
                st.metric(
                    label="🏠 Base Price (Area × Rate)",
                    value=f"₹{base_price:,.2f} L"
                )
            
            with col_res3:
                price_per_sqft = (predicted_price * 100000) / area
                st.metric(
                    label="📊 Effective Rate",
                    value=f"₹{price_per_sqft:,.0f}/sqft"
                )
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Additional insights
            st.info(f"💡 **Insight**: This {bhk} BHK {ptype.lower()} in {location} is estimated at ₹{predicted_price:,.2f} Lakhs")
            
        except Exception as e:
            st.error(f"❌ Prediction error: {str(e)}")
    
    # Footer
    st.markdown("---")
    st.caption("Developed by Sai Haresh Anand S | Powered by Streamlit & Machine Learning")

if __name__ == "__main__":
    main()