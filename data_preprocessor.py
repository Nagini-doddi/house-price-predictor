import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings

warnings.filterwarnings('ignore')

class DataPreprocessor:
    """
    Handles data preprocessing for house price prediction
    """
    
    def __init__(self):
        self.preprocessor = None
        self.target_column = 'price'
        self.feature_names = None
        
    def prepare_features(self, data: pd.DataFrame) -> tuple:
        """
        Prepare features and target for machine learning
        Returns: (X, y) tuple
        """
        try:
            # Make a copy to avoid modifying original data
            df = data.copy()
            
            # Check if target column exists
            if self.target_column not in df.columns:
                print(f"Target column '{self.target_column}' not found in data")
                return None, None
            
            # Remove rows with missing target values
            df = df.dropna(subset=[self.target_column])
            
            if len(df) == 0:
                print("No valid data after removing missing target values")
                return None, None
            
            # Define features
            numeric_features = [
                'bedrooms', 'bathrooms', 'square_feet', 'property_age',
                'garage_spaces', 'lot_size', 'days_on_market'
            ]
            
            categorical_features = [
                'neighborhood', 'property_type', 'status'
            ]
            
            boolean_features = [
                'has_basement', 'has_pool', 'has_fireplace', 'has_ac',
                'recently_renovated', 'waterfront'
            ]
            
            # Filter features that actually exist in the data
            numeric_features = [f for f in numeric_features if f in df.columns]
            categorical_features = [f for f in categorical_features if f in df.columns]
            boolean_features = [f for f in boolean_features if f in df.columns]
            
            # Create feature engineering
            df = self._engineer_features(df)
            
            # Update feature lists with engineered features
            if 'price_per_sqft' in df.columns:
                # We won't use price_per_sqft as a feature since it's derived from target
                pass
            
            if 'total_rooms' in df.columns:
                numeric_features.append('total_rooms')
            
            if 'property_size_category' in df.columns:
                categorical_features.append('property_size_category')
            
            if 'luxury_score' in df.columns:
                numeric_features.append('luxury_score')
            
            # Prepare feature matrix
            all_features = numeric_features + categorical_features + boolean_features
            
            # Check if we have any features
            if not all_features:
                print("No valid features found in data")
                return None, None
            
            X = df[all_features].copy()
            y = df[self.target_column].copy()
            
            # Create preprocessing pipeline
            self.preprocessor = self._create_preprocessor(numeric_features, categorical_features, boolean_features)
            
            # Fit and transform features
            X_processed = self.preprocessor.fit_transform(X)
            
            # Store feature names for later use
            self.feature_names = self._get_feature_names(numeric_features, categorical_features, boolean_features, X)
            
            return X_processed, y
            
        except Exception as e:
            print(f"Error in prepare_features: {e}")
            return None, None
    
    def prepare_single_prediction(self, input_data: dict) -> np.ndarray:
        """
        Prepare a single input for prediction
        """
        try:
            # Convert input to DataFrame
            df = pd.DataFrame([input_data])
            
            # Engineer features
            df = self._engineer_features(df)
            
            # Select features in the same order as training
            if self.feature_names is None:
                raise ValueError("Preprocessor not fitted. Please train models first.")
            
            # Add default values for columns not provided in single prediction
            if 'days_on_market' not in df.columns:
                df['days_on_market'] = 30  # Default to 30 days
            if 'status' not in df.columns:
                df['status'] = 'Active'  # Default to Active status
            
            # Create feature matrix with all required columns (must match training features)
            numeric_features = [
                'bedrooms', 'bathrooms', 'square_feet', 'property_age',
                'garage_spaces', 'lot_size', 'days_on_market', 'total_rooms', 'luxury_score'
            ]
            
            categorical_features = [
                'neighborhood', 'property_type', 'status', 'property_size_category'
            ]
            
            boolean_features = [
                'has_basement', 'has_pool', 'has_fireplace', 'has_ac',
                'recently_renovated', 'waterfront'
            ]
            
            # Filter features that exist
            numeric_features = [f for f in numeric_features if f in df.columns]
            categorical_features = [f for f in categorical_features if f in df.columns]
            boolean_features = [f for f in boolean_features if f in df.columns]
            
            all_features = numeric_features + categorical_features + boolean_features
            
            # Fill missing columns with defaults
            for feature in all_features:
                if feature not in df.columns:
                    if feature in numeric_features:
                        df[feature] = 0
                    elif feature in boolean_features:
                        df[feature] = False
                    else:  # categorical
                        df[feature] = 'Unknown'
            
            X = df[all_features]
            
            # Transform using fitted preprocessor
            X_processed = self.preprocessor.transform(X)
            
            return X_processed
            
        except Exception as e:
            print(f"Error in prepare_single_prediction: {e}")
            # Return a default feature vector
            if self.feature_names is not None:
                return np.zeros((1, len(self.feature_names)))
            else:
                return np.zeros((1, 10))  # Default size
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features
        """
        # Total rooms
        if 'bedrooms' in df.columns and 'bathrooms' in df.columns:
            df['total_rooms'] = df['bedrooms'] + df['bathrooms']
        
        # Property size category
        if 'square_feet' in df.columns:
            size_categories = pd.cut(
                df['square_feet'],
                bins=[0, 1000, 1500, 2500, 10000],
                labels=['Small', 'Medium', 'Large', 'XLarge'],
                include_lowest=True
            )
            df['property_size_category'] = size_categories.astype(str)
        
        # Luxury score (combination of high-end features)
        luxury_features = ['has_pool', 'has_fireplace', 'has_ac', 'recently_renovated', 'waterfront']
        existing_luxury_features = [f for f in luxury_features if f in df.columns]
        
        if existing_luxury_features:
            df['luxury_score'] = df[existing_luxury_features].astype(int).sum(axis=1)
        else:
            df['luxury_score'] = 0
        
        # Property age category
        if 'property_age' in df.columns:
            age_categories = pd.cut(
                df['property_age'],
                bins=[-1, 5, 15, 30, 100],
                labels=['New', 'Modern', 'Mature', 'Old'],
                include_lowest=True
            )
            df['age_category'] = age_categories.astype(str)
        
        # Days on market category
        if 'days_on_market' in df.columns:
            market_time_categories = pd.cut(
                df['days_on_market'],
                bins=[-1, 7, 30, 90, 1000],
                labels=['Quick', 'Normal', 'Slow', 'Stale'],
                include_lowest=True
            )
            df['market_time_category'] = market_time_categories.astype(str)
        
        return df
    
    def _create_preprocessor(self, numeric_features: list, categorical_features: list, boolean_features: list):
        """
        Create preprocessing pipeline
        """
        # Numeric transformer
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical transformer
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Boolean transformer (convert to float to handle NaN, impute, then to int)
        boolean_transformer = Pipeline(steps=[
            ('to_float', FunctionTransformer(lambda x: x.astype(float), validate=False)),
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('to_int', FunctionTransformer(lambda x: x.astype(int), validate=False))
        ])
        
        # Combine transformers
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features),
                ('bool', boolean_transformer, boolean_features)
            ]
        )
        
        return preprocessor
    
    def _get_feature_names(self, numeric_features: list, categorical_features: list, boolean_features: list, X: pd.DataFrame):
        """
        Get feature names after preprocessing
        """
        feature_names = []
        
        # Numeric features
        feature_names.extend(numeric_features)
        
        # Categorical features (one-hot encoded)
        for feature in categorical_features:
            if feature in X.columns:
                unique_values = X[feature].fillna('Unknown').astype(str).unique()
                for value in sorted(unique_values):
                    feature_names.append(f"{feature}_{value}")
        
        # Boolean features
        feature_names.extend(boolean_features)
        
        return feature_names
    
    def get_feature_importance_names(self):
        """
        Get feature names for importance plotting
        """
        return self.feature_names if self.feature_names else []
