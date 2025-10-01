import pandas as pd
import requests
import time
import random
from datetime import datetime, timedelta
import trafilatura
from bs4 import BeautifulSoup
import json
import os
from typing import Optional, Dict, List

class BramptonRealEstateCollector:
    """
    Collects real estate data from various sources for multiple Canadian cities
    """
    
    # City configurations
    CITY_CONFIGS = {
        'Brampton': {
            'province': 'Ontario',
            'bounds': {'north': 43.7315, 'south': 43.6315, 'east': -79.6319, 'west': -79.8019},
            'neighborhoods': [
                "Downtown Brampton", "Bramalea", "Heart Lake", "Springdale",
                "Queen Street Corridor", "Northwood Park", "Fletcher's Creek",
                "Sandalwood", "Castlemore", "Creditview", "Snelgrove"
            ],
            'base_price_multiplier': 1.0
        },
        'Toronto': {
            'province': 'Ontario',
            'bounds': {'north': 43.8554, 'south': 43.5810, 'east': -79.1168, 'west': -79.6391},
            'neighborhoods': [
                "Downtown", "North York", "Scarborough", "Etobicoke", "York",
                "East York", "The Beaches", "High Park", "Yorkville", "Liberty Village"
            ],
            'base_price_multiplier': 1.6
        },
        'Mississauga': {
            'province': 'Ontario',
            'bounds': {'north': 43.6532, 'south': 43.5097, 'east': -79.5204, 'west': -79.7429},
            'neighborhoods': [
                "Port Credit", "Streetsville", "Cooksville", "Lorne Park",
                "Erin Mills", "Meadowvale", "Malton", "Clarkson", "Creditview"
            ],
            'base_price_multiplier': 1.1
        },
        'Ottawa': {
            'province': 'Ontario',
            'bounds': {'north': 45.5375, 'south': 45.2501, 'east': -75.4763, 'west': -76.3553},
            'neighborhoods': [
                "Downtown", "The Glebe", "Westboro", "Kanata", "Barrhaven",
                "Orleans", "Centretown", "Nepean", "Vanier", "Rockcliffe Park"
            ],
            'base_price_multiplier': 0.85
        },
        'Calgary': {
            'province': 'Alberta',
            'bounds': {'north': 51.2113, 'south': 50.8429, 'east': -113.8568, 'west': -114.3136},
            'neighborhoods': [
                "Downtown", "Beltline", "Kensington", "Inglewood", "Mission",
                "Mount Royal", "Bridgeland", "Forest Lawn", "Altadore", "Marda Loop"
            ],
            'base_price_multiplier': 0.75
        },
        'Vancouver': {
            'province': 'British Columbia',
            'bounds': {'north': 49.3237, 'south': 49.1986, 'east': -123.0238, 'west': -123.2249},
            'neighborhoods': [
                "Downtown", "Yaletown", "Kitsilano", "West End", "Gastown",
                "Coal Harbour", "Mount Pleasant", "Commercial Drive", "Kerrisdale", "Dunbar"
            ],
            'base_price_multiplier': 1.8
        }
    }
    
    def __init__(self, city: str = 'Brampton'):
        self.city = city
        self.city_config = self.CITY_CONFIGS.get(city, self.CITY_CONFIGS['Brampton'])
        
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        
        # API endpoints and configurations
        self.crea_api_key = os.getenv("CREA_API_KEY", "demo_key")
        self.realtor_ca_key = os.getenv("REALTOR_CA_KEY", "demo_key")
        
        # City-specific parameters
        self.bounds = self.city_config['bounds']
        self.neighborhoods = self.city_config['neighborhoods']
        self.province = self.city_config['province']
        self.base_price_multiplier = self.city_config['base_price_multiplier']
    
    @classmethod
    def get_available_cities(cls):
        """
        Get list of available cities
        """
        return list(cls.CITY_CONFIGS.keys())

    def collect_data(self, max_listings: int = 200, include_sold: bool = True, max_age_days: int = 90) -> Optional[pd.DataFrame]:
        """
        Main method to collect real estate data from multiple sources
        """
        all_data = []
        
        # Try multiple data sources
        try:
            # Source 1: Try CREA DDF API (if available)
            crea_data = self._collect_from_crea_api(max_listings // 3, include_sold, max_age_days)
            if crea_data is not None and len(crea_data) > 0:
                all_data.append(crea_data)
        except Exception as e:
            print(f"CREA API collection failed: {e}")
        
        try:
            # Source 2: Try Realtor.ca API
            realtor_data = self._collect_from_realtor_ca(max_listings // 3, include_sold, max_age_days)
            if realtor_data is not None and len(realtor_data) > 0:
                all_data.append(realtor_data)
        except Exception as e:
            print(f"Realtor.ca collection failed: {e}")
        
        try:
            # Source 3: Generate realistic sample data based on city market
            sample_data = self._generate_city_sample_data(max_listings)
            if sample_data is not None and len(sample_data) > 0:
                all_data.append(sample_data)
        except Exception as e:
            print(f"Sample data generation failed: {e}")
        
        # Combine all data sources
        if all_data:
            combined_data = pd.concat(all_data, ignore_index=True)
            
            # Remove duplicates and clean data
            combined_data = self._clean_data(combined_data)
            
            # Limit to max_listings
            if len(combined_data) > max_listings:
                combined_data = combined_data.head(max_listings)
            
            return combined_data
        
        return None

    def _collect_from_crea_api(self, max_listings: int, include_sold: bool, max_age_days: int) -> Optional[pd.DataFrame]:
        """
        Collect data from CREA DDF API
        """
        try:
            # CREA DDF API endpoint (hypothetical - would need real endpoint)
            url = "https://api.crea.ca/ddf/listings"
            
            params = {
                'api_key': self.crea_api_key,
                'city': self.city,
                'province': self.province,
                'limit': max_listings,
                'status': 'Active,Sold' if include_sold else 'Active',
                'days_since': max_age_days
            }
            
            response = self.session.get(url, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                return self._parse_crea_response(data)
            else:
                print(f"CREA API returned status code: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"Error collecting from CREA API: {e}")
            return None

    def _collect_from_realtor_ca(self, max_listings: int, include_sold: bool, max_age_days: int) -> Optional[pd.DataFrame]:
        """
        Collect data from Realtor.ca API
        """
        try:
            # Realtor.ca API endpoint (hypothetical - would need real endpoint)
            url = "https://api.realtor.ca/listings"
            
            params = {
                'api_key': self.realtor_ca_key,
                'city': self.city,
                'province': self.province,
                'limit': max_listings,
                'north': self.bounds['north'],
                'south': self.bounds['south'],
                'east': self.bounds['east'],
                'west': self.bounds['west']
            }
            
            response = self.session.get(url, params=params, timeout=30)
            
            if response.status_code == 200:
                data = response.json()
                return self._parse_realtor_response(data)
            else:
                print(f"Realtor.ca API returned status code: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"Error collecting from Realtor.ca API: {e}")
            return None

    def _generate_city_sample_data(self, num_records: int) -> pd.DataFrame:
        """
        Generate realistic sample data based on city-specific real estate market characteristics
        """
        random.seed(42)  # For reproducible results
        
        data = []
        
        for i in range(num_records):
            # Property type distribution (based on city demographics)
            property_types = ['Detached', 'Semi-Detached', 'Townhouse', 'Condo']
            property_weights = [0.45, 0.25, 0.20, 0.10]
            property_type = random.choices(property_types, weights=property_weights)[0]
            
            # Base price ranges by property type (adjusted by city multiplier)
            if property_type == 'Detached':
                base_price = random.uniform(700000, 1500000) * self.base_price_multiplier
                base_sqft = random.uniform(1800, 3500)
                bedrooms = random.choices([3, 4, 5], weights=[0.3, 0.5, 0.2])[0]
            elif property_type == 'Semi-Detached':
                base_price = random.uniform(600000, 1100000) * self.base_price_multiplier
                base_sqft = random.uniform(1400, 2500)
                bedrooms = random.choices([2, 3, 4], weights=[0.2, 0.6, 0.2])[0]
            elif property_type == 'Townhouse':
                base_price = random.uniform(550000, 900000) * self.base_price_multiplier
                base_sqft = random.uniform(1200, 2200)
                bedrooms = random.choices([2, 3, 4], weights=[0.3, 0.5, 0.2])[0]
            else:  # Condo
                base_price = random.uniform(400000, 700000) * self.base_price_multiplier
                base_sqft = random.uniform(600, 1400)
                bedrooms = random.choices([1, 2, 3], weights=[0.3, 0.5, 0.2])[0]
            
            # Other features
            bathrooms = max(1, bedrooms - random.choice([0, 1]))
            if bedrooms >= 3 and random.random() > 0.5:
                bathrooms += 0.5
            
            property_age = random.randint(0, 50)
            garage_spaces = random.choices([0, 1, 2, 3], weights=[0.1, 0.3, 0.5, 0.1])[0]
            
            # Lot size (varies by property type)
            if property_type == 'Detached':
                lot_size = random.uniform(3000, 8000)
            elif property_type == 'Semi-Detached':
                lot_size = random.uniform(2000, 4000)
            elif property_type == 'Townhouse':
                lot_size = random.uniform(1500, 3000)
            else:  # Condo
                lot_size = 0
            
            # Neighborhood (affects price)
            neighborhood = random.choice(self.neighborhoods)
            neighborhood_multiplier = self._get_neighborhood_multiplier(neighborhood)
            
            # Calculate final price with various factors
            price = base_price * neighborhood_multiplier
            
            # Age depreciation
            age_factor = 1 - (property_age * 0.01)  # 1% depreciation per year, capped
            price *= max(0.7, age_factor)
            
            # Feature premiums
            has_basement = random.choice([True, False])
            has_pool = random.choice([True, False]) if property_type != 'Condo' else False
            has_fireplace = random.choice([True, False])
            has_ac = random.choice([True, False])
            recently_renovated = random.choice([True, False])
            waterfront = random.random() < 0.05  # 5% chance
            
            if has_basement:
                price *= 1.05
            if has_pool:
                price *= 1.08
            if has_fireplace:
                price *= 1.03
            if has_ac:
                price *= 1.02
            if recently_renovated:
                price *= 1.10
            if waterfront:
                price *= 1.20
            
            # Generate listing date
            days_ago = random.randint(1, 90)
            date_listed = datetime.now() - timedelta(days=days_ago)
            
            # Days on market
            days_on_market = random.randint(1, max(1, days_ago))
            
            # Status
            status = 'Active' if random.random() > 0.3 else 'Sold'
            
            # City prefix for property_id
            city_prefix = self.city[:3].upper()
            
            record = {
                'property_id': f"{city_prefix}{i:06d}",
                'city': self.city,
                'price': round(price, -3),  # Round to nearest thousand
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'square_feet': int(base_sqft),
                'property_age': property_age,
                'garage_spaces': garage_spaces,
                'lot_size': int(lot_size) if lot_size > 0 else None,
                'neighborhood': neighborhood,
                'property_type': property_type,
                'has_basement': has_basement,
                'has_pool': has_pool,
                'has_fireplace': has_fireplace,
                'has_ac': has_ac,
                'recently_renovated': recently_renovated,
                'waterfront': waterfront,
                'date_listed': date_listed.strftime('%Y-%m-%d'),
                'days_on_market': days_on_market,
                'status': status,
                'latitude': self.bounds['south'] + random.random() * (self.bounds['north'] - self.bounds['south']),
                'longitude': self.bounds['west'] + random.random() * (self.bounds['east'] - self.bounds['west'])
            }
            
            data.append(record)
            
            # Small delay to simulate API calls
            time.sleep(0.01)
        
        return pd.DataFrame(data)

    def _get_neighborhood_multiplier(self, neighborhood: str) -> float:
        """
        Get price multiplier based on neighborhood desirability
        """
        multipliers = {
            "Downtown Brampton": 0.95,
            "Bramalea": 0.90,
            "Heart Lake": 1.10,
            "Springdale": 1.05,
            "Queen Street Corridor": 0.92,
            "Northwood Park": 1.15,
            "Fletcher's Creek": 1.08,
            "Sandalwood": 1.12,
            "Castlemore": 1.20,
            "Creditview": 1.18,
            "Snelgrove": 1.25
        }
        return multipliers.get(neighborhood, 1.0)

    def _parse_crea_response(self, data: Dict) -> pd.DataFrame:
        """
        Parse CREA API response into standardized format
        """
        # This would parse actual CREA API response
        # For now, return empty DataFrame
        return pd.DataFrame()

    def _parse_realtor_response(self, data: Dict) -> pd.DataFrame:
        """
        Parse Realtor.ca API response into standardized format
        """
        # This would parse actual Realtor.ca API response
        # For now, return empty DataFrame
        return pd.DataFrame()

    def _clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and standardize the collected data
        """
        # Remove duplicates based on property_id if available
        if 'property_id' in data.columns:
            data = data.drop_duplicates(subset=['property_id'])
        
        # Remove invalid prices
        if 'price' in data.columns:
            # Filter invalid prices and ensure DataFrame type
            valid_price_mask = (data['price'] > 0) & (data['price'] < 10000000)
            data = data[valid_price_mask].reset_index(drop=True)
        
        # Ensure numeric columns are properly typed
        numeric_columns = ['price', 'bedrooms', 'bathrooms', 'square_feet', 'property_age', 'garage_spaces', 'lot_size', 'days_on_market']
        for col in numeric_columns:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')
        
        # Convert boolean columns
        boolean_columns = ['has_basement', 'has_pool', 'has_fireplace', 'has_ac', 'recently_renovated', 'waterfront']
        for col in boolean_columns:
            if col in data.columns:
                data[col] = data[col].astype(bool)
        
        # Handle missing values
        data = data.dropna(subset=['price', 'bedrooms', 'bathrooms', 'square_feet'])
        
        return data
