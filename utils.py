import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import os
from datetime import datetime

def format_currency(amount) -> str:
    """
    Format a number as currency (CAD)
    """
    try:
        # Handle Series, numpy scalars, and regular numbers
        if hasattr(amount, 'iloc'):
            amount = float(amount.iloc[0])
        elif hasattr(amount, 'item'):
            amount = float(amount.item())
        else:
            amount = float(amount)
        return f"${amount:,.0f}"
    except (ValueError, TypeError, IndexError):
        return "$0"

def format_percentage(value: float) -> str:
    """
    Format a decimal as percentage
    """
    return f"{value * 100:.1f}%"

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive regression metrics
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # Additional metrics
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100  # Mean Absolute Percentage Error
    
    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'mape': mape
    }

def get_property_insights(data: pd.DataFrame) -> Dict[str, str]:
    """
    Generate insights from property data
    """
    insights = {}
    
    try:
        # Price insights
        if 'price' in data.columns:
            avg_price = data['price'].mean()
            median_price = data['price'].median()
            price_std = data['price'].std()
            
            insights['price_summary'] = f"Average price is {format_currency(avg_price)} with a median of {format_currency(median_price)}"
            insights['price_variation'] = f"Price variation is {format_currency(price_std)} (std deviation)"
        
        # Size insights
        if 'square_feet' in data.columns:
            avg_size = data['square_feet'].mean()
            insights['size_summary'] = f"Average property size is {avg_size:,.0f} square feet"
        
        # Property type insights
        if 'property_type' in data.columns:
            most_common = data['property_type'].mode()[0]
            count = (data['property_type'] == most_common).sum()
            percentage = (count / len(data)) * 100
            insights['type_summary'] = f"{most_common} properties are most common ({percentage:.1f}% of listings)"
        
        # Neighborhood insights
        if 'neighborhood' in data.columns:
            neighborhood_prices = data.groupby('neighborhood')['price'].mean().sort_values(ascending=False)
            most_expensive = neighborhood_prices.index[0]
            least_expensive = neighborhood_prices.index[-1]
            insights['neighborhood_summary'] = f"Most expensive: {most_expensive}, Least expensive: {least_expensive}"
        
        # Market timing insights
        if 'days_on_market' in data.columns:
            avg_dom = data['days_on_market'].mean()
            insights['market_timing'] = f"Properties stay on market for {avg_dom:.0f} days on average"
        
    except Exception as e:
        insights['error'] = f"Error generating insights: {e}"
    
    return insights

def validate_input_data(data: Dict) -> List[str]:
    """
    Validate input data for prediction
    """
    errors = []
    
    # Required fields
    required_fields = ['bedrooms', 'bathrooms', 'square_feet', 'property_type', 'neighborhood']
    
    for field in required_fields:
        if field not in data or data[field] is None:
            errors.append(f"Missing required field: {field}")
    
    # Validate numeric ranges
    if 'bedrooms' in data:
        try:
            bedrooms = float(data['bedrooms'])
            if bedrooms < 1 or bedrooms > 20:
                errors.append("Bedrooms must be between 1 and 20")
        except (ValueError, TypeError):
            errors.append("Bedrooms must be a number")
    
    if 'bathrooms' in data:
        try:
            bathrooms = float(data['bathrooms'])
            if bathrooms < 1 or bathrooms > 20:
                errors.append("Bathrooms must be between 1 and 20")
        except (ValueError, TypeError):
            errors.append("Bathrooms must be a number")
    
    if 'square_feet' in data:
        try:
            sqft = float(data['square_feet'])
            if sqft < 200 or sqft > 20000:
                errors.append("Square feet must be between 200 and 20,000")
        except (ValueError, TypeError):
            errors.append("Square feet must be a number")
    
    if 'property_age' in data:
        try:
            age = float(data['property_age'])
            if age < 0 or age > 200:
                errors.append("Property age must be between 0 and 200 years")
        except (ValueError, TypeError):
            errors.append("Property age must be a number")
    
    return errors

def save_model_results(results: Dict, filename: str = None) -> str:
    """
    Save model training results to file
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"model_results_{timestamp}.json"
    
    try:
        # Prepare data for JSON serialization
        serializable_results = {}
        
        for model_name, model_info in results.items():
            serializable_results[model_name] = {
                'metrics': model_info['metrics'],
                'feature_names': model_info.get('feature_names', [])
            }
            
            # Convert numpy arrays to lists
            if 'feature_importance' in model_info and model_info['feature_importance'] is not None:
                serializable_results[model_name]['feature_importance'] = model_info['feature_importance'].tolist()
        
        import json
        with open(filename, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        return filename
        
    except Exception as e:
        print(f"Error saving results: {e}")
        return None

def load_model_results(filename: str) -> Optional[Dict]:
    """
    Load model training results from file
    """
    try:
        import json
        with open(filename, 'r') as f:
            results = json.load(f)
        return results
    except Exception as e:
        print(f"Error loading results: {e}")
        return None

def get_comparable_properties(data: pd.DataFrame, target_property: Dict, n_comparables: int = 5) -> pd.DataFrame:
    """
    Find comparable properties based on similarity
    """
    try:
        # Create a copy of data
        comparables = data.copy()
        
        # Calculate similarity score based on key features
        score = 0
        
        if 'bedrooms' in target_property and 'bedrooms' in comparables.columns:
            bedroom_diff = abs(comparables['bedrooms'] - target_property['bedrooms'])
            score += 1 / (1 + bedroom_diff)
        
        if 'bathrooms' in target_property and 'bathrooms' in comparables.columns:
            bathroom_diff = abs(comparables['bathrooms'] - target_property['bathrooms'])
            score += 1 / (1 + bathroom_diff)
        
        if 'square_feet' in target_property and 'square_feet' in comparables.columns:
            sqft_diff = abs(comparables['square_feet'] - target_property['square_feet']) / target_property['square_feet']
            score += 1 / (1 + sqft_diff)
        
        if 'property_type' in target_property and 'property_type' in comparables.columns:
            type_match = (comparables['property_type'] == target_property['property_type']).astype(int)
            score += type_match
        
        if 'neighborhood' in target_property and 'neighborhood' in comparables.columns:
            neighborhood_match = (comparables['neighborhood'] == target_property['neighborhood']).astype(int)
            score += neighborhood_match * 2  # Weight neighborhood higher
        
        # Sort by similarity and return top matches
        comparables['similarity_score'] = score
        comparables = comparables.sort_values('similarity_score', ascending=False)
        
        return comparables.head(n_comparables)
        
    except Exception as e:
        print(f"Error finding comparables: {e}")
        return pd.DataFrame()

def calculate_affordability_metrics(price: float, income: float) -> Dict[str, float]:
    """
    Calculate affordability metrics for a given price and income
    """
    # Standard affordability ratios (Canadian standards)
    max_housing_cost_ratio = 0.32  # 32% of gross income
    max_debt_service_ratio = 0.40  # 40% of gross income for all debt
    
    # Calculate monthly values (assuming annual income)
    monthly_income = income / 12
    monthly_housing_cost = price * 0.05 / 12  # Approximate 5% of home value per year
    
    # Calculate ratios
    housing_cost_ratio = monthly_housing_cost / monthly_income if monthly_income > 0 else float('inf')
    
    # Down payment calculations (assuming 20% down)
    down_payment = price * 0.20
    mortgage_amount = price - down_payment
    
    return {
        'monthly_income': monthly_income,
        'monthly_housing_cost': monthly_housing_cost,
        'housing_cost_ratio': housing_cost_ratio,
        'down_payment_required': down_payment,
        'mortgage_amount': mortgage_amount,
        'affordable': housing_cost_ratio <= max_housing_cost_ratio
    }

def generate_market_report(data: pd.DataFrame) -> str:
    """
    Generate a text-based market report
    """
    try:
        report_lines = []
        report_lines.append("=== BRAMPTON REAL ESTATE MARKET REPORT ===")
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        report_lines.append("")
        
        # Market overview
        total_listings = len(data)
        avg_price = data['price'].mean()
        median_price = data['price'].median()
        
        report_lines.append("MARKET OVERVIEW:")
        report_lines.append(f"• Total listings analyzed: {total_listings:,}")
        report_lines.append(f"• Average price: {format_currency(avg_price)}")
        report_lines.append(f"• Median price: {format_currency(median_price)}")
        report_lines.append("")
        
        # Property types
        if 'property_type' in data.columns:
            report_lines.append("PROPERTY TYPE BREAKDOWN:")
            type_counts = data['property_type'].value_counts()
            for prop_type, count in type_counts.items():
                percentage = (count / total_listings) * 100
                avg_price_type = data[data['property_type'] == prop_type]['price'].mean()
                report_lines.append(f"• {prop_type}: {count} listings ({percentage:.1f}%) - Avg: {format_currency(avg_price_type)}")
            report_lines.append("")
        
        # Top neighborhoods
        if 'neighborhood' in data.columns:
            report_lines.append("TOP NEIGHBORHOODS BY AVERAGE PRICE:")
            neighborhood_prices = data.groupby('neighborhood')['price'].agg(['mean', 'count'])
            neighborhood_prices = neighborhood_prices[neighborhood_prices['count'] >= 3].sort_values('mean', ascending=False)
            
            for neighborhood, row in neighborhood_prices.head(5).iterrows():
                report_lines.append(f"• {neighborhood}: {format_currency(row['mean'])} ({int(row['count'])} listings)")
            report_lines.append("")
        
        # Size analysis
        if 'square_feet' in data.columns:
            avg_size = data['square_feet'].mean()
            price_per_sqft = avg_price / avg_size
            report_lines.append("SIZE ANALYSIS:")
            report_lines.append(f"• Average size: {avg_size:,.0f} sq ft")
            report_lines.append(f"• Price per sq ft: {format_currency(price_per_sqft)}")
            report_lines.append("")
        
        return "\n".join(report_lines)
        
    except Exception as e:
        return f"Error generating report: {e}"
