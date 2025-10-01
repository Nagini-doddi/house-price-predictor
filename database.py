import os
import json
import pickle
import base64
from datetime import datetime
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import warnings

warnings.filterwarnings('ignore')

Base = declarative_base()

def safe_int(value, default=None):
    """Safely convert value to int, handling NaN and None"""
    if pd.isna(value) or value is None:
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default

def safe_float(value, default=None):
    """Safely convert value to float, handling NaN and None"""
    if pd.isna(value) or value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default

class DataCollection(Base):
    __tablename__ = 'data_collections'
    
    id = Column(Integer, primary_key=True)
    city = Column(String(100))
    collection_date = Column(DateTime, default=datetime.utcnow)
    num_records = Column(Integer)
    avg_price = Column(Float)
    median_price = Column(Float)
    data_source = Column(String(100))
    collection_metadata = Column(JSON)

class TrainedModel(Base):
    __tablename__ = 'trained_models'
    
    id = Column(Integer, primary_key=True)
    city = Column(String(100))
    model_name = Column(String(100))
    training_date = Column(DateTime, default=datetime.utcnow)
    mae = Column(Float)
    rmse = Column(Float)
    r2_score = Column(Float)
    cv_score = Column(Float)
    test_size = Column(Float)
    cv_folds = Column(Integer)
    num_features = Column(Integer)
    feature_names = Column(JSON)
    feature_importance = Column(JSON)
    model_params = Column(JSON)
    is_active = Column(Boolean, default=True)

class Prediction(Base):
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True)
    prediction_date = Column(DateTime, default=datetime.utcnow)
    model_id = Column(Integer)
    model_name = Column(String(100))
    predicted_price = Column(Float)
    input_features = Column(JSON)
    ensemble_price = Column(Float)

class PropertyData(Base):
    __tablename__ = 'property_data'
    
    id = Column(Integer, primary_key=True)
    collection_id = Column(Integer)
    property_id = Column(String(100))
    city = Column(String(100))
    price = Column(Float)
    bedrooms = Column(Integer)
    bathrooms = Column(Float)
    square_feet = Column(Integer)
    property_age = Column(Integer)
    garage_spaces = Column(Integer)
    lot_size = Column(Integer)
    neighborhood = Column(String(100))
    property_type = Column(String(50))
    has_basement = Column(Boolean)
    has_pool = Column(Boolean)
    has_fireplace = Column(Boolean)
    has_ac = Column(Boolean)
    recently_renovated = Column(Boolean)
    waterfront = Column(Boolean)
    date_listed = Column(String(20))
    days_on_market = Column(Integer)
    status = Column(String(20))
    created_at = Column(DateTime, default=datetime.utcnow)

class DatabaseManager:
    def __init__(self):
        self.database_url = os.getenv('DATABASE_URL')
        if not self.database_url:
            # Fallback to SQLite if DATABASE_URL not set
            self.database_url = 'sqlite:///app.db'
            print("DATABASE_URL not found, using SQLite fallback: app.db")
        
        self.engine = create_engine(self.database_url)
        self.Session = sessionmaker(bind=self.engine)
        
    def init_db(self):
        """Initialize database tables"""
        Base.metadata.create_all(self.engine)
        
    def save_data_collection(self, data: pd.DataFrame, source: str = "sample", city: Optional[str] = None) -> Optional[int]:
        """Save a data collection run"""
        session = self.Session()
        try:
            # Extract city from data if not provided
            if city is None and 'city' in data.columns:
                city = data['city'].iloc[0] if len(data) > 0 else None
            
            collection = DataCollection(
                city=city if city is not None else "",
                num_records=len(data),
                avg_price=float(data['price'].mean()) if 'price' in data.columns else None,
                median_price=float(data['price'].median()) if 'price' in data.columns else None,
                data_source=source,
                collection_metadata={
                    'columns': list(data.columns),
                    'neighborhoods': data['neighborhood'].unique().tolist() if 'neighborhood' in data.columns else []
                }
            )
            session.add(collection)
            session.commit()
            collection_id = collection.id
            
            # Save individual properties
            for _, row in data.iterrows():
                # Extract boolean values safely with explicit type handling
                def safe_bool(val):
                    if pd.isna(val):
                        return False
                    return bool(val)
                
                property_data = PropertyData(
                    collection_id=collection_id,
                    property_id=str(row.get('property_id', '')),
                    city=str(row.get('city', '')),
                    price=safe_float(row.get('price'), 0),
                    bedrooms=safe_int(row.get('bedrooms'), 0),
                    bathrooms=safe_float(row.get('bathrooms'), 0),
                    square_feet=safe_int(row.get('square_feet'), 0),
                    property_age=safe_int(row.get('property_age'), 0),
                    garage_spaces=safe_int(row.get('garage_spaces'), 0),
                    lot_size=safe_int(row.get('lot_size')),
                    neighborhood=str(row.get('neighborhood', '')),
                    property_type=str(row.get('property_type', '')),
                    has_basement=safe_bool(row.get('has_basement', False)),
                    has_pool=safe_bool(row.get('has_pool', False)),
                    has_fireplace=safe_bool(row.get('has_fireplace', False)),
                    has_ac=safe_bool(row.get('has_ac', False)),
                    recently_renovated=safe_bool(row.get('recently_renovated', False)),
                    waterfront=safe_bool(row.get('waterfront', False)),
                    date_listed=str(row.get('date_listed', '')),
                    days_on_market=safe_int(row.get('days_on_market')),
                    status=str(row.get('status', ''))
                )
                session.add(property_data)
            
            session.commit()
            # Return the ID value (safely handle SQLAlchemy Column type)
            result_id: int = collection_id  # type: ignore[assignment]
            return result_id
        except Exception as e:
            session.rollback()
            print(f"Error saving data collection: {e}")
            return None
        finally:
            session.close()
    
    def save_trained_model(self, model_name: str, model_info: Dict, training_params: Dict, city: Optional[str] = None) -> Optional[int]:
        """Save a trained model's metadata and performance"""
        session = self.Session()
        try:
            metrics = model_info['metrics']
            
            # Convert feature importance to JSON-serializable format
            feature_importance_json = None
            if 'feature_importance' in model_info and model_info['feature_importance'] is not None:
                feature_importance_json = {
                    'values': model_info['feature_importance'].tolist(),
                    'names': model_info.get('feature_names', [])
                }
            
            trained_model = TrainedModel(
                city=city if city is not None else "",
                model_name=model_name,
                mae=float(metrics['mae']),
                rmse=float(metrics['rmse']),
                r2_score=float(metrics['r2']),
                cv_score=float(metrics['cv_score']),
                test_size=float(training_params.get('test_size', 0.2)),
                cv_folds=int(training_params.get('cv_folds', 5)),
                num_features=len(model_info.get('feature_names', [])),
                feature_names=model_info.get('feature_names', []),
                feature_importance=feature_importance_json,
                model_params=training_params
            )
            session.add(trained_model)
            session.commit()
            # Return the ID value (safely handle SQLAlchemy Column type)
            result_id: int = trained_model.id  # type: ignore[assignment]
            return result_id
        except Exception as e:
            session.rollback()
            print(f"Error saving trained model: {e}")
            return None
        finally:
            session.close()
    
    def save_prediction(self, model_name: str, predicted_price: float, input_features: Dict, 
                       ensemble_price: Optional[float] = None, model_id: Optional[int] = None) -> Optional[int]:
        """Save a prediction"""
        session = self.Session()
        try:
            prediction = Prediction(
                model_name=model_name,
                model_id=model_id,
                predicted_price=float(predicted_price),
                input_features=input_features,
                ensemble_price=float(ensemble_price) if ensemble_price else None
            )
            session.add(prediction)
            session.commit()
            # Return the ID value (safely handle SQLAlchemy Column type)
            result_id: int = prediction.id  # type: ignore[assignment]
            return result_id
        except Exception as e:
            session.rollback()
            print(f"Error saving prediction: {e}")
            return None
        finally:
            session.close()
    
    def get_recent_collections(self, limit: int = 10) -> List[Dict]:
        """Get recent data collections"""
        session = self.Session()
        try:
            collections = session.query(DataCollection).order_by(
                DataCollection.collection_date.desc()
            ).limit(limit).all()
            
            return [{
                'id': c.id,
                'collection_date': c.collection_date.isoformat(),
                'num_records': c.num_records,
                'avg_price': c.avg_price,
                'median_price': c.median_price,
                'data_source': c.data_source
            } for c in collections]
        finally:
            session.close()
    
    def get_model_history(self, model_name: Optional[str] = None, limit: int = 10) -> List[Dict]:
        """Get model training history"""
        session = self.Session()
        try:
            query = session.query(TrainedModel).filter(TrainedModel.is_active == True)
            if model_name:
                query = query.filter(TrainedModel.model_name == model_name)
            
            models = query.order_by(TrainedModel.training_date.desc()).limit(limit).all()
            
            return [{
                'id': m.id,
                'model_name': m.model_name,
                'training_date': m.training_date.isoformat(),
                'mae': m.mae,
                'rmse': m.rmse,
                'r2_score': m.r2_score,
                'cv_score': m.cv_score
            } for m in models]
        finally:
            session.close()
    
    def get_prediction_history(self, limit: int = 50) -> List[Dict]:
        """Get prediction history"""
        session = self.Session()
        try:
            predictions = session.query(Prediction).order_by(
                Prediction.prediction_date.desc()
            ).limit(limit).all()
            
            return [{
                'id': p.id,
                'prediction_date': p.prediction_date.isoformat(),
                'model_name': p.model_name,
                'predicted_price': p.predicted_price,
                'ensemble_price': p.ensemble_price,
                'input_features': p.input_features
            } for p in predictions]
        finally:
            session.close()
    
    def get_all_property_data(self, collection_id: Optional[int] = None) -> pd.DataFrame:
        """Get all stored property data"""
        session = self.Session()
        try:
            query = session.query(PropertyData)
            if collection_id:
                query = query.filter(PropertyData.collection_id == collection_id)
            
            properties = query.all()
            
            if not properties:
                return pd.DataFrame()
            
            data = []
            for p in properties:
                data.append({
                    'property_id': p.property_id,
                    'price': p.price,
                    'bedrooms': p.bedrooms,
                    'bathrooms': p.bathrooms,
                    'square_feet': p.square_feet,
                    'property_age': p.property_age,
                    'garage_spaces': p.garage_spaces,
                    'lot_size': p.lot_size,
                    'neighborhood': p.neighborhood,
                    'property_type': p.property_type,
                    'has_basement': p.has_basement,
                    'has_pool': p.has_pool,
                    'has_fireplace': p.has_fireplace,
                    'has_ac': p.has_ac,
                    'recently_renovated': p.recently_renovated,
                    'waterfront': p.waterfront,
                    'date_listed': p.date_listed,
                    'days_on_market': p.days_on_market,
                    'status': p.status
                })
            
            return pd.DataFrame(data)
        finally:
            session.close()
