import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os

from data_collector import BramptonRealEstateCollector
from data_preprocessor import DataPreprocessor
from model_trainer import ModelTrainer
from visualization import VisualizationManager
from utils import format_currency, calculate_metrics
from database import DatabaseManager

# Page configuration
st.set_page_config(
    page_title="Brampton House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize database
if 'db_manager' not in st.session_state:
    try:
        st.session_state.db_manager = DatabaseManager()
        st.session_state.db_manager.init_db()
    except Exception as e:
        st.session_state.db_manager = None
        print(f"Database initialization failed: {e}")

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'real_estate_data' not in st.session_state:
    st.session_state.real_estate_data = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = {}

def main():
    # Sidebar for city selection
    st.sidebar.title("🏙️ City Selection")
    available_cities = BramptonRealEstateCollector.get_available_cities()
    
    # Initialize selected city in session state
    if 'selected_city' not in st.session_state:
        st.session_state.selected_city = 'Brampton'
    
    selected_city = st.sidebar.selectbox(
        "Select City:",
        available_cities,
        index=available_cities.index(st.session_state.selected_city) if st.session_state.selected_city in available_cities else 0
    )
    
    # Update session state if city changed
    if selected_city != st.session_state.selected_city:
        st.session_state.selected_city = selected_city
        st.session_state.data_loaded = False
        st.session_state.models_trained = False
        st.session_state.real_estate_data = None
        st.session_state.trained_models = {}
        st.rerun()
    
    st.title(f"🏠 {selected_city} House Price Predictor")
    st.markdown(f"AI/ML Real Estate Price Prediction with Real-time {selected_city} Data")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["Data Collection", "Data Analysis", "Model Training", "Neighborhood Analysis", "Price Prediction", "Market Dashboard", "Session History"]
    )
    
    if page == "Data Collection":
        data_collection_page()
    elif page == "Data Analysis":
        data_analysis_page()
    elif page == "Model Training":
        model_training_page()
    elif page == "Neighborhood Analysis":
        neighborhood_analysis_page()
    elif page == "Price Prediction":
        prediction_page()
    elif page == "Market Dashboard":
        dashboard_page()
    elif page == "Session History":
        session_history_page()

@st.cache_data(ttl=3600, show_spinner="Loading cached data...")
def fetch_real_estate_data(city: str, max_listings: int, include_sold: bool, max_age_days: int):
    """Cached data collection function"""
    collector = BramptonRealEstateCollector(city=city)
    return collector.collect_data(
        max_listings=max_listings,
        include_sold=include_sold,
        max_age_days=max_age_days
    )

def data_collection_page():
    selected_city = st.session_state.selected_city
    st.header("📊 Real Estate Data Collection")
    st.markdown(f"Collect real-time house pricing data from {selected_city}")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Data Sources")
        st.write("• MLS Listings")
        st.write("• Public Housing APIs")
        st.write("• Real Estate Websites")
        st.write("• Government Housing Data")
    
    with col2:
        st.subheader("Collection Settings")
        max_listings = st.number_input("Maximum listings to collect", min_value=50, max_value=1000, value=200)
        include_sold = st.checkbox("Include recently sold properties", value=True)
        data_age_days = st.number_input("Data age limit (days)", min_value=1, max_value=365, value=90)
    
    # Add cache control with bypass option
    col_a, col_b, col_c = st.columns([2, 1, 1])
    with col_a:
        collect_button = st.button("🔄 Collect Data", type="primary")
    with col_b:
        bypass_cache = st.checkbox("Bypass cache", help="Force fresh data collection")
    with col_c:
        if st.button("🗑️ Clear Cache"):
            fetch_real_estate_data.clear()
            st.success("Cache cleared!")
    
    if collect_button:
        with st.spinner(f"Collecting real estate data from {selected_city}..."):
            try:
                # Clear cache if bypass is enabled
                if bypass_cache:
                    fetch_real_estate_data.clear()
                
                # Use cached function
                data = fetch_real_estate_data(selected_city, max_listings, include_sold, data_age_days)
                
                if data is not None and len(data) > 0:
                    st.session_state.real_estate_data = data
                    st.session_state.data_loaded = True
                    
                    # Save to database
                    if st.session_state.db_manager:
                        try:
                            collection_id = st.session_state.db_manager.save_data_collection(
                                data, f"{selected_city} Data", city=selected_city
                            )
                            st.session_state.collection_id = collection_id
                        except Exception as e:
                            print(f"Error saving to database: {e}")
                    
                    st.success(f"✅ Successfully collected {len(data)} property records!")
                    
                    # Display basic statistics
                    st.subheader("📈 Collection Summary")
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Total Properties", len(data))
                    with col2:
                        avg_price = data['price'].mean()
                        st.metric("Average Price", format_currency(avg_price))
                    with col3:
                        median_price = data['price'].median()
                        st.metric("Median Price", format_currency(median_price))
                    with col4:
                        unique_neighborhoods = int(data['neighborhood'].nunique()) if 'neighborhood' in data.columns else 0
                        st.metric("Neighborhoods", unique_neighborhoods)
                    
                    # Show sample data
                    st.subheader("📋 Sample Data")
                    st.dataframe(data.head(10))
                    
                else:
                    st.error("❌ No data collected. Please check your internet connection and try again.")
                    
            except Exception as e:
                st.error(f"❌ Error collecting data: {str(e)}")
                st.info("This might be due to API rate limits or website restrictions. Please try again later.")

def data_analysis_page():
    st.header("📈 Data Analysis & Visualization")
    
    if not st.session_state.data_loaded or st.session_state.real_estate_data is None:
        st.warning("⚠️ Please collect data first from the Data Collection page.")
        return
    
    data = st.session_state.real_estate_data
    viz_manager = VisualizationManager()
    
    # Data overview
    st.subheader("🔍 Dataset Overview")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Records", len(data))
    with col2:
        st.metric("Features", len(data.columns))
    with col3:
        missing_pct = (data.isnull().sum().sum() / (len(data) * len(data.columns))) * 100
        st.metric("Missing Data %", f"{missing_pct:.1f}%")
    
    # Price distribution
    st.subheader("💰 Price Distribution")
    fig_price_dist = viz_manager.create_price_distribution(data)
    st.plotly_chart(fig_price_dist, use_container_width=True)
    
    # Feature analysis
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏠 Property Type Distribution")
        if 'property_type' in data.columns:
            fig_property_type = viz_manager.create_property_type_distribution(data)
            st.plotly_chart(fig_property_type, use_container_width=True)
    
    with col2:
        st.subheader("📍 Neighborhood Analysis")
        if 'neighborhood' in data.columns:
            fig_neighborhood = viz_manager.create_neighborhood_analysis(data)
            st.plotly_chart(fig_neighborhood, use_container_width=True)
    
    # Correlation analysis
    st.subheader("🔗 Feature Correlation Analysis")
    numeric_columns = data.select_dtypes(include=[np.number]).columns
    if len(numeric_columns) > 1:
        fig_correlation = viz_manager.create_correlation_heatmap(data)
        st.plotly_chart(fig_correlation, use_container_width=True)

def model_training_page():
    st.header("🤖 Machine Learning Model Training")
    
    if not st.session_state.data_loaded or st.session_state.real_estate_data is None:
        st.warning("⚠️ Please collect data first from the Data Collection page.")
        return
    
    data = st.session_state.real_estate_data
    
    st.subheader("⚙️ Training Configuration")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Model Selection:**")
        train_linear = st.checkbox("Linear Regression", value=True)
        train_rf = st.checkbox("Random Forest", value=True)
        train_xgb = st.checkbox("XGBoost", value=True)
    
    with col2:
        st.write("**Training Parameters:**")
        test_size = st.slider("Test set size", 0.1, 0.4, 0.2)
        cv_folds = st.number_input("Cross-validation folds", 3, 10, 5)
        random_state = st.number_input("Random state", 0, 100, 42)
    
    if st.button("🚀 Train Models", type="primary"):
        with st.spinner("Training machine learning models..."):
            try:
                # Preprocess data
                preprocessor = DataPreprocessor()
                X, y = preprocessor.prepare_features(data)
                
                if X is None or y is None:
                    st.error("❌ Failed to prepare features. Please check your data.")
                    return
                
                # Train models
                trainer = ModelTrainer()
                models_to_train = []
                
                if train_linear:
                    models_to_train.append('linear_regression')
                if train_rf:
                    models_to_train.append('random_forest')
                if train_xgb:
                    models_to_train.append('xgboost')
                
                if not models_to_train:
                    st.error("❌ Please select at least one model to train.")
                    return
                
                results = trainer.train_models(
                    X, y, 
                    models=models_to_train,
                    test_size=test_size,
                    cv_folds=cv_folds,
                    random_state=random_state
                )
                
                st.session_state.trained_models = results
                st.session_state.models_trained = True
                st.session_state.preprocessor = preprocessor  # Save fitted preprocessor
                
                # Save trained models to database
                if st.session_state.db_manager:
                    try:
                        training_params = {
                            'test_size': test_size,
                            'cv_folds': cv_folds,
                            'random_state': random_state
                        }
                        for model_name, model_info in results.items():
                            st.session_state.db_manager.save_trained_model(
                                model_name, model_info, training_params, city=st.session_state.selected_city
                            )
                    except Exception as e:
                        print(f"Error saving models to database: {e}")
                
                st.success("✅ Models trained successfully!")
                
                # Display results
                st.subheader("📊 Model Performance Comparison")
                
                # Create performance comparison table
                performance_data = []
                for model_name, model_info in results.items():
                    metrics = model_info['metrics']
                    performance_data.append({
                        'Model': model_name.replace('_', ' ').title(),
                        'MAE': f"{metrics['mae']:.2f}",
                        'RMSE': f"{metrics['rmse']:.2f}",
                        'R²': f"{metrics['r2']:.3f}",
                        'CV Score': f"{metrics['cv_score']:.3f}"
                    })
                
                performance_df = pd.DataFrame(performance_data)
                st.dataframe(performance_df)
                
                # Visualize model performance
                viz_manager = VisualizationManager()
                fig_performance = viz_manager.create_model_comparison(results)
                st.plotly_chart(fig_performance, use_container_width=True)
                
                # Feature importance for tree-based models
                for model_name, model_info in results.items():
                    if 'feature_importance' in model_info and model_info['feature_importance'] is not None:
                        st.subheader(f"🎯 Feature Importance - {model_name.replace('_', ' ').title()}")
                        fig_importance = viz_manager.create_feature_importance(
                            model_info['feature_importance'], 
                            model_info['feature_names']
                        )
                        st.plotly_chart(fig_importance, use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Error training models: {str(e)}")

def prediction_page():
    st.header("🎯 House Price Prediction")
    
    if not st.session_state.models_trained or not st.session_state.trained_models:
        st.warning("⚠️ Please train models first from the Model Training page.")
        return
    
    st.subheader("🏠 Enter Property Details")
    
    # Input form
    col1, col2, col3 = st.columns(3)
    
    with col1:
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
        bathrooms = st.number_input("Bathrooms", min_value=1.0, max_value=10.0, value=2.0, step=0.5)
        square_feet = st.number_input("Square Feet", min_value=500, max_value=10000, value=1500)
    
    with col2:
        property_age = st.number_input("Property Age (years)", min_value=0, max_value=100, value=10)
        garage_spaces = st.number_input("Garage Spaces", min_value=0, max_value=5, value=1)
        lot_size = st.number_input("Lot Size (sq ft)", min_value=1000, max_value=50000, value=5000)
    
    with col3:
        # These would be populated based on actual data
        neighborhood = st.selectbox("Neighborhood", [
            "Downtown Brampton", "Bramalea", "Heart Lake", "Springdale", 
            "Queen Street Corridor", "Northwood Park", "Fletcher's Creek"
        ])
        property_type = st.selectbox("Property Type", [
            "Detached", "Semi-Detached", "Townhouse", "Condo"
        ])
    
    # Additional features
    st.subheader("🔧 Additional Features")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        has_basement = st.checkbox("Finished Basement")
        has_pool = st.checkbox("Swimming Pool")
    
    with col2:
        has_fireplace = st.checkbox("Fireplace")
        has_ac = st.checkbox("Central Air Conditioning")
    
    with col3:
        recently_renovated = st.checkbox("Recently Renovated")
        waterfront = st.checkbox("Waterfront Property")
    
    if st.button("💡 Predict Price", type="primary"):
        try:
            # Use the fitted preprocessor from session state
            if 'preprocessor' not in st.session_state:
                st.error("❌ Please train models first to create a preprocessor.")
                return
            
            preprocessor = st.session_state.preprocessor
            input_features = preprocessor.prepare_single_prediction({
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'square_feet': square_feet,
                'property_age': property_age,
                'garage_spaces': garage_spaces,
                'lot_size': lot_size,
                'neighborhood': neighborhood,
                'property_type': property_type,
                'has_basement': has_basement,
                'has_pool': has_pool,
                'has_fireplace': has_fireplace,
                'has_ac': has_ac,
                'recently_renovated': recently_renovated,
                'waterfront': waterfront
            })
            
            st.subheader("🎯 Price Predictions")
            
            predictions = {}
            for model_name, model_info in st.session_state.trained_models.items():
                try:
                    model = model_info['model']
                    prediction = model.predict(input_features)[0]
                    predictions[model_name] = prediction
                except Exception as e:
                    st.error(f"Error with {model_name}: {str(e)}")
            
            if predictions:
                # Calculate ensemble prediction
                ensemble_price = np.mean(list(predictions.values()))
                
                # Save predictions to database
                if st.session_state.db_manager:
                    try:
                        input_data_dict = {
                            'bedrooms': bedrooms,
                            'bathrooms': bathrooms,
                            'square_feet': square_feet,
                            'property_age': property_age,
                            'garage_spaces': garage_spaces,
                            'lot_size': lot_size,
                            'neighborhood': neighborhood,
                            'property_type': property_type
                        }
                        for model_name, price in predictions.items():
                            st.session_state.db_manager.save_prediction(
                                model_name, price, input_data_dict, ensemble_price
                            )
                    except Exception as e:
                        print(f"Error saving predictions to database: {e}")
                
                # Display predictions
                col1, col2, col3 = st.columns(3)
                colors = ['success', 'info', 'warning']
                
                for i, (model_name, price) in enumerate(predictions.items()):
                    with [col1, col2, col3][i % 3]:
                        st.metric(
                            label=model_name.replace('_', ' ').title(),
                            value=format_currency(price)
                        )
                st.metric(
                    label="🎯 Ensemble Average",
                    value=format_currency(ensemble_price),
                    delta=None
                )
                
                # Price range estimation
                min_price = min(predictions.values())
                max_price = max(predictions.values())
                st.info(f"💰 **Price Range:** {format_currency(min_price)} - {format_currency(max_price)}")
                
                # Confidence metrics
                price_std = float(np.std(list(predictions.values())))
                confidence = max(0.0, 100 - (price_std / ensemble_price * 100))
                st.metric("🎯 Prediction Confidence", f"{confidence:.1f}%")
                
        except Exception as e:
            st.error(f"❌ Error making prediction: {str(e)}")

def dashboard_page():
    st.header("📊 Brampton Real Estate Market Dashboard")
    
    if not st.session_state.data_loaded or st.session_state.real_estate_data is None:
        st.warning("⚠️ Please collect data first from the Data Collection page.")
        return
    
    data = st.session_state.real_estate_data
    viz_manager = VisualizationManager()
    
    # Market overview
    st.subheader("🏘️ Market Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_price = data['price'].mean()
        st.metric("Average Price", format_currency(avg_price))
    
    with col2:
        median_price = data['price'].median()
        st.metric("Median Price", format_currency(median_price))
    
    with col3:
        total_listings = len(data)
        st.metric("Total Listings", total_listings)
    
    with col4:
        if 'days_on_market' in data.columns:
            avg_dom = data['days_on_market'].mean()
            st.metric("Avg Days on Market", f"{avg_dom:.0f}")
        else:
            st.metric("Price/SqFt", format_currency(avg_price / data['square_feet'].mean()) if 'square_feet' in data.columns else "N/A")
    
    # Price trends
    st.subheader("📈 Price Trends")
    if 'date_listed' in data.columns:
        fig_trends = viz_manager.create_price_trends(data)
        st.plotly_chart(fig_trends, use_container_width=True)
    
    # Neighborhood comparison
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🗺️ Price by Neighborhood")
        if 'neighborhood' in data.columns:
            fig_neighborhood_prices = viz_manager.create_neighborhood_price_comparison(data)
            st.plotly_chart(fig_neighborhood_prices, use_container_width=True)
    
    with col2:
        st.subheader("🏠 Property Size Distribution")
        if 'square_feet' in data.columns:
            fig_size_dist = viz_manager.create_size_distribution(data)
            st.plotly_chart(fig_size_dist, use_container_width=True)
    
    # Market insights
    st.subheader("💡 Market Insights")
    
    try:
        insights = []
        
        # Price insights
        if 'price' in data.columns:
            price_q1 = data['price'].quantile(0.25)
            price_q3 = data['price'].quantile(0.75)
            insights.append(f"• 50% of properties are priced between {format_currency(price_q1)} and {format_currency(price_q3)}")
        
        # Size insights
        if 'square_feet' in data.columns:
            avg_sqft = data['square_feet'].mean()
            insights.append(f"• Average home size is {avg_sqft:.0f} square feet")
        
        # Property type insights
        if 'property_type' in data.columns:
            most_common_type = data['property_type'].mode()[0]
            type_pct = (data['property_type'] == most_common_type).mean() * 100
            insights.append(f"• {most_common_type} properties make up {type_pct:.1f}% of listings")
        
        for insight in insights:
            st.write(insight)
            
    except Exception as e:
        st.write("Market analysis in progress...")

def neighborhood_analysis_page():
    st.header("🏘️ Neighborhood-Specific Analysis")
    st.markdown("Train and analyze neighborhood-specific pricing models for local market insights")
    
    if not st.session_state.data_loaded:
        st.warning("⚠️ Please collect data first from the Data Collection page")
        return
    
    data = st.session_state.real_estate_data
    
    if 'neighborhood' not in data.columns:
        st.error("❌ No neighborhood data available")
        return
    
    # Analysis Settings
    st.subheader("⚙️ Analysis Settings")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        min_samples = st.number_input("Minimum samples per neighborhood", min_value=10, max_value=100, value=15)
    with col2:
        model_type = st.selectbox("Model Type", ["random_forest", "xgboost", "linear_regression"])
    with col3:
        test_size = st.slider("Test Size", min_value=0.1, max_value=0.3, value=0.2, step=0.05)
    
    # Train neighborhood models
    if st.button("🎯 Train Neighborhood Models", type="primary"):
        with st.spinner("Training neighborhood-specific models..."):
            try:
                trainer = ModelTrainer()
                
                # First analyze neighborhood factors
                st.subheader("📊 Neighborhood Characteristics")
                neighborhood_analysis = trainer.analyze_neighborhood_factors(data)
                
                # Display neighborhood statistics
                neighborhood_stats = []
                for neighborhood, stats in neighborhood_analysis.items():
                    neighborhood_stats.append({
                        'Neighborhood': neighborhood,
                        'Properties': stats['sample_count'],
                        'Avg Price': stats['price_stats']['avg_price'],
                        'Median Price': stats['price_stats']['median_price'],
                        'Price/SqFt': stats['price_per_sqft'],
                        'Avg Bedrooms': stats['property_stats'].get('avg_bedrooms', 0),
                        'Avg SqFt': stats['property_stats'].get('avg_square_feet', 0)
                    })
                
                stats_df = pd.DataFrame(neighborhood_stats).sort_values('Avg Price', ascending=False)
                st.dataframe(stats_df.style.format({
                    'Avg Price': '${:,.0f}',
                    'Median Price': '${:,.0f}',
                    'Price/SqFt': '${:.2f}',
                    'Avg Bedrooms': '{:.1f}',
                    'Avg SqFt': '{:,.0f}'
                }), use_container_width=True)
                
                # Train neighborhood models
                st.subheader("🤖 Training Neighborhood Models")
                neighborhood_results = trainer.train_neighborhood_models(
                    data, 
                    neighborhood_col='neighborhood',
                    min_samples=min_samples,
                    model_name=model_type,
                    test_size=test_size
                )
                
                if neighborhood_results:
                    st.success(f"✅ Successfully trained models for {len(neighborhood_results)} neighborhoods!")
                    
                    # Store results
                    st.session_state.neighborhood_models = neighborhood_results
                    st.session_state.neighborhood_analysis = neighborhood_analysis
                    
                    # Compare with general model if available
                    if st.session_state.trained_models and 'random_forest' in st.session_state.trained_models:
                        general_r2 = st.session_state.trained_models['random_forest']['metrics']['r2']
                        comparison_df = trainer.compare_neighborhood_performance(neighborhood_results, general_r2)
                        
                        if comparison_df is not None:
                            st.subheader("📈 Model Performance Comparison")
                            st.markdown("*Comparing neighborhood-specific models against general model*")
                            st.dataframe(comparison_df.style.format({
                                'R² Score': '{:.3f}',
                                'MAE': '${:,.0f}',
                                'RMSE': '${:,.0f}',
                                'Avg Price': '${:,.0f}',
                                'Price Std': '${:,.0f}',
                                'vs General Model': '{:+.3f}'
                            }), use_container_width=True)
                    
                    # Visualize performance
                    st.subheader("📊 Performance Visualization")
                    
                    # R² Score comparison
                    perf_data = []
                    for neighborhood, result in neighborhood_results.items():
                        perf_data.append({
                            'Neighborhood': neighborhood,
                            'R² Score': result['metrics']['r2'],
                            'MAE': result['metrics']['mae'],
                            'Samples': result['metrics']['samples']
                        })
                    
                    perf_df = pd.DataFrame(perf_data).sort_values('R² Score', ascending=False)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig_r2 = px.bar(
                            perf_df, 
                            x='Neighborhood', 
                            y='R² Score',
                            title='R² Score by Neighborhood',
                            color='R² Score',
                            color_continuous_scale='Viridis'
                        )
                        fig_r2.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig_r2, use_container_width=True)
                    
                    with col2:
                        fig_mae = px.bar(
                            perf_df, 
                            x='Neighborhood', 
                            y='MAE',
                            title='Mean Absolute Error by Neighborhood',
                            color='MAE',
                            color_continuous_scale='Reds_r'
                        )
                        fig_mae.update_layout(xaxis_tickangle=-45)
                        st.plotly_chart(fig_mae, use_container_width=True)
                    
                else:
                    st.warning("⚠️ No neighborhoods had sufficient data for model training")
                
            except Exception as e:
                st.error(f"❌ Error during neighborhood analysis: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
    
    # Display existing neighborhood models
    if 'neighborhood_models' in st.session_state and st.session_state.neighborhood_models:
        st.subheader("🏘️ Neighborhood Insights")
        
        # Select neighborhood for detailed view
        selected_neighborhood = st.selectbox(
            "Select Neighborhood",
            list(st.session_state.neighborhood_models.keys())
        )
        
        if selected_neighborhood:
            result = st.session_state.neighborhood_models[selected_neighborhood]
            analysis = st.session_state.neighborhood_analysis.get(selected_neighborhood, {})
            
            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("R² Score", f"{result['metrics']['r2']:.3f}")
            with col2:
                st.metric("MAE", format_currency(result['metrics']['mae']))
            with col3:
                st.metric("Avg Price", format_currency(result['price_stats']['mean']))
            with col4:
                st.metric("Properties", result['metrics']['samples'])
            
            # Feature importance
            if result.get('feature_importance'):
                st.subheader("🔑 Key Pricing Factors")
                feature_imp = result['feature_importance']
                feature_df = pd.DataFrame({
                    'Feature': feature_imp.keys(),
                    'Importance': feature_imp.values()
                }).sort_values('Importance', ascending=False).head(10)
                
                fig_imp = px.bar(
                    feature_df,
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title=f'Top 10 Price Factors in {selected_neighborhood}'
                )
                st.plotly_chart(fig_imp, use_container_width=True)
            
            # Neighborhood characteristics
            if analysis:
                st.subheader("📋 Neighborhood Characteristics")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Property Features**")
                    prop_stats = analysis.get('property_stats', {})
                    for key, value in prop_stats.items():
                        st.write(f"• {key.replace('avg_', 'Average ').title()}: {value:.1f}")
                
                with col2:
                    st.write("**Feature Prevalence**")
                    feature_prev = analysis.get('feature_prevalence', {})
                    for key, value in feature_prev.items():
                        st.write(f"• {key.replace('_', ' ').title()}: {value:.1f}%")

def session_history_page():
    st.header("📜 Session History & Data Export")
    st.markdown("View past data collections, trained models, and predictions")
    
    if not st.session_state.db_manager:
        st.warning("⚠️ Database not available. History features are disabled.")
        return
    
    tab1, tab2, tab3, tab4 = st.tabs(["Data Collections", "Trained Models", "Predictions", "Data Export"])
    
    with tab1:
        st.subheader("📊 Recent Data Collections")
        try:
            collections = st.session_state.db_manager.get_recent_collections(limit=10)
            if collections:
                collections_df = pd.DataFrame(collections)
                collections_df['collection_date'] = pd.to_datetime(collections_df['collection_date'])
                collections_df['avg_price'] = collections_df['avg_price'].apply(lambda x: format_currency(x) if pd.notna(x) else 'N/A')
                collections_df['median_price'] = collections_df['median_price'].apply(lambda x: format_currency(x) if pd.notna(x) else 'N/A')
                st.dataframe(collections_df, use_container_width=True)
            else:
                st.info("No data collections found.")
        except Exception as e:
            st.error(f"Error loading collections: {str(e)}")
    
    with tab2:
        st.subheader("🤖 Trained Models History")
        try:
            models = st.session_state.db_manager.get_model_history(limit=10)
            if models:
                models_df = pd.DataFrame(models)
                models_df['training_date'] = pd.to_datetime(models_df['training_date'])
                models_df['mae'] = models_df['mae'].apply(format_currency)
                models_df['rmse'] = models_df['rmse'].apply(format_currency)
                st.dataframe(models_df, use_container_width=True)
                
                # Model performance comparison chart
                if len(models_df) > 1:
                    fig = px.line(models_df, x='training_date', y='r2_score', 
                                 color='model_name', title='Model Performance Over Time',
                                 markers=True)
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No trained models found.")
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
    
    with tab3:
        st.subheader("🎯 Recent Predictions")
        try:
            predictions = st.session_state.db_manager.get_prediction_history(limit=20)
            if predictions:
                predictions_df = pd.DataFrame(predictions)
                predictions_df['prediction_date'] = pd.to_datetime(predictions_df['prediction_date'])
                predictions_df['predicted_price'] = predictions_df['predicted_price'].apply(format_currency)
                predictions_df['ensemble_price'] = predictions_df['ensemble_price'].apply(lambda x: format_currency(x) if pd.notna(x) else 'N/A')
                st.dataframe(predictions_df[['prediction_date', 'model_name', 'predicted_price', 'ensemble_price']], use_container_width=True)
            else:
                st.info("No predictions found.")
        except Exception as e:
            st.error(f"Error loading predictions: {str(e)}")
    
    with tab4:
        st.subheader("📥 Data Export")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Export Current Dataset**")
            if st.session_state.data_loaded and st.session_state.real_estate_data is not None:
                data = st.session_state.real_estate_data
                
                # CSV export - handle NaN values
                csv_data = data.fillna('').to_csv(index=False)
                st.download_button(
                    label="📄 Download as CSV",
                    data=csv_data,
                    file_name=f"{st.session_state.selected_city}_real_estate_data.csv",
                    mime="text/csv"
                )
                
                # JSON export - handle NaN and datetime
                export_data = data.copy()
                # Convert datetime columns to strings
                for col in export_data.select_dtypes(include=['datetime64']).columns:
                    export_data[col] = export_data[col].astype(str)
                json_data = export_data.fillna('null').to_json(orient='records', indent=2)
                st.download_button(
                    label="📋 Download as JSON",
                    data=json_data,
                    file_name=f"{st.session_state.selected_city}_real_estate_data.json",
                    mime="application/json"
                )
                
                st.success(f"✅ Ready to export {len(data)} records")
            else:
                st.info("No data loaded. Please collect data first.")
        
        with col2:
            st.write("**Export from Database**")
            try:
                if 'collection_id' in st.session_state and st.session_state.collection_id:
                    db_data = st.session_state.db_manager.get_all_property_data(
                        collection_id=st.session_state.collection_id
                    )
                    if not db_data.empty:
                        # Handle NaN values in export
                        csv_data = db_data.fillna('').to_csv(index=False)
                        st.download_button(
                            label="📄 Download Database Data (CSV)",
                            data=csv_data,
                            file_name=f"database_export_{st.session_state.collection_id}.csv",
                            mime="text/csv"
                        )
                        st.success(f"✅ {len(db_data)} records from database")
                    else:
                        st.info("No data in database for this collection.")
                else:
                    st.info("No collection ID available. Collect data first.")
            except Exception as e:
                st.error(f"Error exporting from database: {str(e)}")

if __name__ == "__main__":
    main()
