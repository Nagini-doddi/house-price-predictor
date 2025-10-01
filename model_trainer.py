import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings

# Gate XGBoost import - make it optional
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available. Install with: pip install xgboost")

warnings.filterwarnings('ignore')

class ModelTrainer:
    """
    Handles training and evaluation of multiple machine learning models
    """
    
    def __init__(self):
        self.models = {}
        self.results = {}
    
    def train_models(self, X, y, models=['linear_regression', 'random_forest', 'xgboost'], 
                    test_size=0.2, cv_folds=5, random_state=42):
        """
        Train multiple models and return results
        """
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
            
            results = {}
            
            for model_name in models:
                print(f"Training {model_name}...")
                
                # Initialize model
                model = self._get_model(model_name, random_state)
                
                if model is None:
                    continue
                
                try:
                    # Train model
                    model.fit(X_train, y_train)
                    
                    # Make predictions
                    y_pred = model.predict(X_test)
                    
                    # Calculate metrics
                    mae = mean_absolute_error(y_test, y_pred)
                    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                    r2 = r2_score(y_test, y_pred)
                    
                    # Cross-validation score
                    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='r2')
                    cv_score = cv_scores.mean()
                    
                    # Feature importance (for tree-based models)
                    feature_importance = None
                    if hasattr(model, 'feature_importances_'):
                        feature_importance = model.feature_importances_  # type: ignore[attr-defined]
                    elif hasattr(model, 'coef_'):
                        feature_importance = np.abs(model.coef_)  # type: ignore[attr-defined]
                    
                    # Store results
                    results[model_name] = {
                        'model': model,
                        'metrics': {
                            'mae': mae,
                            'rmse': rmse,
                            'r2': r2,
                            'cv_score': cv_score,
                            'cv_std': cv_scores.std()
                        },
                        'predictions': {
                            'y_test': y_test,
                            'y_pred': y_pred
                        },
                        'feature_importance': feature_importance,
                        'feature_names': self._get_feature_names(X.shape[1])
                    }
                    
                    print(f"✅ {model_name} trained successfully")
                    print(f"   R² Score: {r2:.3f}")
                    print(f"   MAE: ${mae:,.0f}")
                    print(f"   RMSE: ${rmse:,.0f}")
                    
                except Exception as e:
                    print(f"❌ Error training {model_name}: {e}")
                    continue
            
            return results
            
        except Exception as e:
            print(f"Error in train_models: {e}")
            return {}
    
    def _get_model(self, model_name: str, random_state: int = 42):
        """
        Get model instance by name
        """
        if model_name == 'linear_regression':
            return LinearRegression()
        
        elif model_name == 'random_forest':
            return RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1
            )
        
        elif model_name == 'xgboost':
            if not XGBOOST_AVAILABLE:
                print("XGBoost not available. Skipping.")
                return None
            # Safe to use xgb here since XGBOOST_AVAILABLE is True
            import xgboost as xgb  # Import locally to satisfy type checker
            return xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=random_state,
                n_jobs=-1
            )
        
        else:
            print(f"Unknown model: {model_name}")
            return None
    
    def _get_feature_names(self, n_features: int):
        """
        Generate generic feature names
        """
        return [f"feature_{i}" for i in range(n_features)]
    
    def compare_models(self, results: dict):
        """
        Compare model performance
        """
        if not results:
            return None
        
        comparison_data = []
        
        for model_name, model_info in results.items():
            metrics = model_info['metrics']
            comparison_data.append({
                'Model': model_name.replace('_', ' ').title(),
                'R² Score': metrics['r2'],
                'MAE': metrics['mae'],
                'RMSE': metrics['rmse'],
                'CV Score': metrics['cv_score'],
                'CV Std': metrics['cv_std']
            })
        
        return pd.DataFrame(comparison_data).sort_values('R² Score', ascending=False)
    
    def get_best_model(self, results: dict):
        """
        Get the best performing model based on R² score
        """
        if not results:
            return None, None
        
        best_score = -np.inf
        best_model_name = None
        best_model = None
        
        for model_name, model_info in results.items():
            r2_score = model_info['metrics']['r2']
            if r2_score > best_score:
                best_score = r2_score
                best_model_name = model_name
                best_model = model_info['model']
        
        return best_model_name, best_model
    
    def predict_with_confidence(self, model, X, model_name: str):
        """
        Make predictions with confidence intervals (for applicable models)
        """
        predictions = model.predict(X)
        
        # For Random Forest, we can calculate prediction intervals
        if model_name == 'random_forest' and hasattr(model, 'estimators_'):
            # Get predictions from all trees
            tree_predictions = np.array([tree.predict(X) for tree in model.estimators_])
            
            # Calculate confidence intervals
            predictions_std = np.std(tree_predictions, axis=0)
            lower_bound = predictions - 1.96 * predictions_std
            upper_bound = predictions + 1.96 * predictions_std
            
            return {
                'predictions': predictions,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'std': predictions_std
            }
        
        else:
            # For other models, return predictions only
            return {
                'predictions': predictions,
                'lower_bound': None,
                'upper_bound': None,
                'std': None
            }
    
    def evaluate_model_stability(self, X, y, model_name: str, n_iterations: int = 10):
        """
        Evaluate model stability through multiple train/test splits
        """
        scores = []
        
        for i in range(n_iterations):
            # Create different train/test splits
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=i
            )
            
            # Train model
            model = self._get_model(model_name, random_state=i)
            if model is None:
                continue
            model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test)
            r2 = r2_score(y_test, y_pred)
            scores.append(r2)
        
        return {
            'mean_score': np.mean(scores),
            'std_score': np.std(scores),
            'min_score': np.min(scores),
            'max_score': np.max(scores),
            'scores': scores
        }
    
    def train_neighborhood_models(self, data, neighborhood_col='neighborhood', 
                                  min_samples=15, model_name='random_forest', test_size=0.2, random_state=42):
        """
        Train separate models for each neighborhood with sufficient data
        """
        try:
            results = {}
            
            # Get unique neighborhoods
            neighborhoods = data[neighborhood_col].unique()
            
            for neighborhood in neighborhoods:
                # Filter data for this neighborhood
                neighborhood_data = data[data[neighborhood_col] == neighborhood]
                
                # Skip if insufficient samples
                if len(neighborhood_data) < min_samples:
                    print(f"⚠️  {neighborhood}: Insufficient data ({len(neighborhood_data)} samples)")
                    continue
                
                print(f"\nTraining model for {neighborhood}...")
                
                # Prepare features - exclude non-numeric and identifier columns
                exclude_cols = ['price', neighborhood_col, 'property_id', 'date_listed', 'status', 'property_type']
                X = neighborhood_data.drop(exclude_cols, axis=1, errors='ignore')
                y = neighborhood_data['price']
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state
                )
                
                # Train model
                model = self._get_model(model_name, random_state)
                if model is None:
                    print(f"⚠️  {neighborhood}: Model creation failed")
                    continue
                    
                model.fit(X_train, y_train)
                
                # Evaluate
                y_pred = model.predict(X_test)
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                
                # Get feature importance
                feature_importance = None
                if hasattr(model, 'feature_importances_'):
                    feature_importance = dict(zip(X.columns, model.feature_importances_))  # type: ignore[attr-defined]
                
                # Store results
                results[neighborhood] = {
                    'model': model,
                    'metrics': {
                        'mae': mae,
                        'rmse': rmse,
                        'r2': r2,
                        'samples': len(neighborhood_data),
                        'train_samples': len(X_train),
                        'test_samples': len(X_test)
                    },
                    'feature_importance': feature_importance,
                    'price_stats': {
                        'mean': neighborhood_data['price'].mean(),
                        'median': neighborhood_data['price'].median(),
                        'std': neighborhood_data['price'].std(),
                        'min': neighborhood_data['price'].min(),
                        'max': neighborhood_data['price'].max()
                    }
                }
                
                print(f"✅ {neighborhood}: R² = {r2:.3f}, MAE = ${mae:,.0f}, Samples = {len(neighborhood_data)}")
            
            return results
            
        except Exception as e:
            print(f"Error in train_neighborhood_models: {e}")
            return {}
    
    def analyze_neighborhood_factors(self, data, neighborhood_col='neighborhood'):
        """
        Analyze pricing factors and characteristics by neighborhood
        """
        try:
            analysis = {}
            
            neighborhoods = data[neighborhood_col].unique()
            
            for neighborhood in neighborhoods:
                neighborhood_data = data[data[neighborhood_col] == neighborhood]
                
                # Price statistics
                price_stats = {
                    'avg_price': neighborhood_data['price'].mean(),
                    'median_price': neighborhood_data['price'].median(),
                    'price_std': neighborhood_data['price'].std(),
                    'price_range': neighborhood_data['price'].max() - neighborhood_data['price'].min()
                }
                
                # Property characteristics
                property_stats = {}
                for col in ['bedrooms', 'bathrooms', 'square_feet', 'property_age', 'garage_spaces']:
                    if col in neighborhood_data.columns:
                        property_stats[f'avg_{col}'] = neighborhood_data[col].mean()
                
                # Feature prevalence
                feature_prevalence = {}
                for col in ['has_basement', 'has_pool', 'has_fireplace', 'has_ac', 'waterfront', 'recently_renovated']:
                    if col in neighborhood_data.columns:
                        feature_prevalence[col] = neighborhood_data[col].mean() * 100  # Percentage
                
                # Property type distribution
                property_type_dist = {}
                if 'property_type' in neighborhood_data.columns:
                    property_type_dist = neighborhood_data['property_type'].value_counts().to_dict()
                
                analysis[neighborhood] = {
                    'sample_count': len(neighborhood_data),
                    'price_stats': price_stats,
                    'property_stats': property_stats,
                    'feature_prevalence': feature_prevalence,
                    'property_type_dist': property_type_dist,
                    'price_per_sqft': price_stats['avg_price'] / property_stats.get('avg_square_feet', 1)
                }
            
            return analysis
            
        except Exception as e:
            print(f"Error in analyze_neighborhood_factors: {e}")
            return {}
    
    def compare_neighborhood_performance(self, neighborhood_results, general_model_r2):
        """
        Compare neighborhood-specific models against general model
        """
        try:
            comparison = []
            
            for neighborhood, result in neighborhood_results.items():
                metrics = result['metrics']
                price_stats = result['price_stats']
                
                comparison.append({
                    'Neighborhood': neighborhood,
                    'Samples': metrics['samples'],
                    'R² Score': metrics['r2'],
                    'MAE': metrics['mae'],
                    'RMSE': metrics['rmse'],
                    'Avg Price': price_stats['mean'],
                    'Price Std': price_stats['std'],
                    'vs General Model': metrics['r2'] - general_model_r2
                })
            
            df = pd.DataFrame(comparison).sort_values('R² Score', ascending=False)
            return df
            
        except Exception as e:
            print(f"Error in compare_neighborhood_performance: {e}")
            return None
