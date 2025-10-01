# Canadian House Price Predictor

## Overview

The Canadian House Price Predictor is a real estate analytics and machine learning application built with Streamlit. It provides AI-powered price predictions for residential properties across multiple Canadian cities including Brampton, Toronto, Vancouver, Calgary, Montreal, and Ottawa. The system collects real estate data from multiple sources, preprocesses it, trains various ML models (Linear Regression, Random Forest, XGBoost), and provides interactive visualizations for market analysis and price predictions.

The application features a multi-page interface including data collection, analysis, model training, price prediction, market dashboard, and neighborhood analysis capabilities, all designed to help users understand and predict property values across Canadian real estate markets with city-specific insights.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Framework: Streamlit**
- **Rationale**: Chosen for rapid development of data science applications with minimal frontend code
- **Multi-page Navigation**: Uses Streamlit's selectbox for page routing between Data Collection, Data Analysis, Model Training, Price Prediction, Market Dashboard, and Neighborhood Analysis
- **Session State Management**: Implements Streamlit session state to persist data, models, and application state across reruns
- **Multi-City Support**: City selector in sidebar allows switching between Brampton, Toronto, Vancouver, Calgary, Montreal, and Ottawa with automatic session state reset
- **Wide Layout**: Configured with wide layout to accommodate data tables and complex visualizations

**Visualization Layer: Plotly**
- **Rationale**: Selected for interactive, publication-quality visualizations that integrate seamlessly with Streamlit
- **Components**: Utilizes Plotly Express for quick charts and Plotly Graph Objects for custom, complex visualizations
- **Color Consistency**: Uses a centralized color palette in VisualizationManager for brand consistency

### Backend Architecture

**Modular Component Design**
- **Data Collection Module** (`data_collector.py`): Handles web scraping and API integration for real estate data
  - Uses requests and BeautifulSoup for web scraping
  - Supports multiple data sources (CREA DDF API, Realtor.ca)
  - Implements rate limiting and user agent rotation for ethical scraping
  - Multi-city support with city-specific neighborhoods, price multipliers, and geographic boundaries
  - Supported cities: Brampton, Toronto, Vancouver, Calgary, Montreal, Ottawa

- **Data Preprocessing Module** (`data_preprocessor.py`): Transforms raw data for ML consumption
  - Uses scikit-learn's ColumnTransformer for feature engineering
  - Separates numeric and categorical feature handling
  - Implements imputation strategies for missing data
  - Returns preprocessed features and target variables as tuple

- **Model Training Module** (`model_trainer.py`): Manages ML model lifecycle
  - Supports multiple algorithms: Linear Regression, Random Forest, XGBoost
  - Implements train-test split with configurable test size
  - Provides cross-validation capabilities
  - Stores trained models and evaluation metrics

- **Visualization Module** (`visualization.py`): Centralized plotting logic
  - Class-based design for reusable chart components
  - Handles price distributions, correlation heatmaps, trend analysis
  - Consistent styling through shared color palette

- **Utilities Module** (`utils.py`): Shared helper functions
  - Currency formatting for Canadian dollars
  - Percentage formatting
  - Comprehensive metrics calculation (MAE, MSE, RMSE, R², MAPE)

### Machine Learning Pipeline

**Multi-Model Approach**
- **Problem**: Need to compare different algorithms for price prediction accuracy
- **Solution**: Train and evaluate three models simultaneously (Linear Regression, Random Forest, XGBoost)
- **Pros**: Provides model comparison, reduces overfitting risk through ensemble potential
- **Cons**: Increased computational overhead, more complex model management

**Preprocessing Pipeline**
- **Problem**: Mixed data types (numeric and categorical) require different transformations
- **Solution**: sklearn's ColumnTransformer with separate pipelines for numeric (StandardScaler) and categorical (OneHotEncoder) features
- **Pros**: Maintains data integrity, prevents data leakage, reproducible transformations
- **Cons**: Pipeline complexity increases debugging difficulty

**Feature Engineering**
- Numeric features: bedrooms, bathrooms, square_feet, property_age, garage_spaces, lot_size, days_on_market
- Categorical features: neighborhood, property_type, status
- Handles missing values through imputation before model training

### Data Storage

**PostgreSQL Database with City Tracking**
- **Database Module** (`database.py`): Manages all database operations with NaN-safe conversion utilities
- **Tables**:
  - `data_collections`: Stores metadata about data collection runs (id, city, collection_date, num_records, avg_price, median_price, data_source, collection_metadata)
  - `property_data`: Stores individual property records (id, collection_id, property_id, city, price, bedrooms, bathrooms, square_feet, neighborhood, property_type, status, and 20+ other fields)
  - `trained_models`: Stores ML model metadata and performance (id, city, model_name, training_date, mae, rmse, r2_score, cv_score, test_size, cv_folds, num_features, feature_names, feature_importance, model_params, is_active)
  - `predictions`: Stores prediction history (id, model_id, prediction_date, predicted_price, actual_price, input_features)
- **Multi-City Isolation**: All tables include city column for proper data isolation across different markets
- **NaN Handling**: Custom utilities (convert_nan_to_none, convert_none_to_nan) ensure safe conversion between pandas and PostgreSQL
- **Pros**: Persistent data across sessions, supports production scale, enables historical analysis
- **Cons**: Requires database setup, slightly more complex than in-memory storage

**In-Memory Storage with Session State**
- **Solution**: Streamlit session state for storing DataFrames and trained model objects during active session
- **Pros**: Fast access during session, no database queries for active data
- **Cons**: Data lost on server restart, requires database sync for persistence

**File-Based Configuration**
- Environment variables for API keys (CREA_API_KEY, REALTOR_CA_KEY)
- PostgreSQL connection via DATABASE_URL environment variable
- Supports local data loading through file paths

## External Dependencies

### Third-Party Libraries

**Data Manipulation & Analysis**
- `pandas`: DataFrame operations and data manipulation
- `numpy`: Numerical computing and array operations

**Machine Learning**
- `scikit-learn`: Preprocessing, model training, evaluation metrics
- `xgboost`: Gradient boosting algorithm for advanced predictions

**Web Scraping & Data Collection**
- `requests`: HTTP library for API calls and web requests
- `beautifulsoup4`: HTML parsing for web scraping
- `trafilatura`: Text extraction from web content

**Visualization**
- `plotly`: Interactive plotting library (express and graph_objects modules)
- `streamlit`: Web application framework and UI components

### External APIs & Data Sources

**Real Estate Data APIs**
- **CREA DDF API**: Canadian Real Estate Association data feed (requires API key)
- **Realtor.ca API**: Canadian real estate listings (requires API key)
- Both configured through environment variables with demo key fallbacks

**Geographic Data**
- Brampton geographic boundaries: Hardcoded bounding box (lat: 43.6315-43.7315, long: -79.8019--79.6319)
- Neighborhood data: Predefined list of 11 Brampton neighborhoods (Downtown Brampton, Bramalea, Heart Lake, etc.)
- Toronto: Price multiplier 1.2×, 12 neighborhoods
- Vancouver: Price multiplier 1.5×, 10 neighborhoods
- Calgary: Price multiplier 0.75×, 10 neighborhoods
- Montreal: Price multiplier 0.65×, 10 neighborhoods
- Ottawa: Price multiplier 0.80×, 9 neighborhoods

### Service Integration Patterns

**Rate-Limited Web Scraping**
- Implements session management with custom User-Agent headers
- Random delays between requests for ethical scraping
- Error handling and retry logic (implied by API structure)

**Model Persistence**
- Models stored in session state dictionary (`st.session_state.trained_models`)
- No external model registry or MLflow integration currently implemented