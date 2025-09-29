import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff

class VisualizationManager:
    """
    Handles all visualization and plotting for the real estate application
    """
    
    def __init__(self):
        self.color_palette = [
            '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
            '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
        ]
    
    def create_price_distribution(self, data: pd.DataFrame) -> go.Figure:
        """
        Create price distribution histogram
        """
        fig = px.histogram(
            data, 
            x='price',
            nbins=30,
            title='Price Distribution in Brampton',
            labels={'price': 'Price ($)', 'count': 'Number of Properties'},
            color_discrete_sequence=[self.color_palette[0]]
        )
        
        # Add mean and median lines
        mean_price = data['price'].mean()
        median_price = data['price'].median()
        
        fig.add_vline(
            x=mean_price, 
            line_dash="dash", 
            line_color="red",
            annotation_text=f"Mean: ${mean_price:,.0f}"
        )
        
        fig.add_vline(
            x=median_price, 
            line_dash="dash", 
            line_color="green",
            annotation_text=f"Median: ${median_price:,.0f}"
        )
        
        fig.update_layout(
            xaxis_title="Price ($)",
            yaxis_title="Number of Properties",
            showlegend=False
        )
        
        return fig
    
    def create_property_type_distribution(self, data: pd.DataFrame) -> go.Figure:
        """
        Create property type distribution pie chart
        """
        property_counts = data['property_type'].value_counts()
        
        fig = px.pie(
            values=property_counts.values,
            names=property_counts.index,
            title='Property Type Distribution',
            color_discrete_sequence=self.color_palette
        )
        
        fig.update_traces(textposition='inside', textinfo='percent+label')
        
        return fig
    
    def create_neighborhood_analysis(self, data: pd.DataFrame) -> go.Figure:
        """
        Create neighborhood price analysis
        """
        neighborhood_stats = data.groupby('neighborhood')['price'].agg(['mean', 'count']).reset_index()
        neighborhood_stats = neighborhood_stats[neighborhood_stats['count'] >= 3]  # Filter neighborhoods with few listings
        neighborhood_stats = neighborhood_stats.sort_values('mean', ascending=True)
        
        fig = px.bar(
            neighborhood_stats,
            x='mean',
            y='neighborhood',
            orientation='h',
            title='Average Price by Neighborhood',
            labels={'mean': 'Average Price ($)', 'neighborhood': 'Neighborhood'},
            color='mean',
            color_continuous_scale='Viridis'
        )
        
        fig.update_layout(
            xaxis_title="Average Price ($)",
            yaxis_title="Neighborhood",
            coloraxis_colorbar_title="Price ($)"
        )
        
        return fig
    
    def create_correlation_heatmap(self, data: pd.DataFrame) -> go.Figure:
        """
        Create correlation heatmap for numeric features
        """
        # Select numeric columns
        numeric_columns = data.select_dtypes(include=[np.number]).columns
        correlation_matrix = data[numeric_columns].corr()
        
        fig = px.imshow(
            correlation_matrix,
            title='Feature Correlation Heatmap',
            color_continuous_scale='RdBu_r',
            aspect='auto'
        )
        
        fig.update_layout(
            xaxis_title="Features",
            yaxis_title="Features"
        )
        
        return fig
    
    def create_model_comparison(self, results: dict) -> go.Figure:
        """
        Create model performance comparison chart
        """
        model_names = []
        mae_values = []
        rmse_values = []
        r2_values = []
        
        for model_name, model_info in results.items():
            metrics = model_info['metrics']
            model_names.append(model_name.replace('_', ' ').title())
            mae_values.append(metrics['mae'])
            rmse_values.append(metrics['rmse'])
            r2_values.append(metrics['r2'])
        
        # Create subplots
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=('Mean Absolute Error', 'Root Mean Square Error', 'R² Score'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # MAE
        fig.add_trace(
            go.Bar(x=model_names, y=mae_values, name='MAE', marker_color=self.color_palette[0]),
            row=1, col=1
        )
        
        # RMSE
        fig.add_trace(
            go.Bar(x=model_names, y=rmse_values, name='RMSE', marker_color=self.color_palette[1]),
            row=1, col=2
        )
        
        # R²
        fig.add_trace(
            go.Bar(x=model_names, y=r2_values, name='R²', marker_color=self.color_palette[2]),
            row=1, col=3
        )
        
        fig.update_layout(
            title_text="Model Performance Comparison",
            showlegend=False,
            height=400
        )
        
        return fig
    
    def create_feature_importance(self, importance_values: np.ndarray, feature_names: list) -> go.Figure:
        """
        Create feature importance chart
        """
        # Get top 15 features
        if len(importance_values) > 15:
            top_indices = np.argsort(importance_values)[-15:]
            importance_values = importance_values[top_indices]
            feature_names = [feature_names[i] for i in top_indices]
        
        # Sort by importance
        sorted_indices = np.argsort(importance_values)
        importance_values = importance_values[sorted_indices]
        feature_names = [feature_names[i] for i in sorted_indices]
        
        fig = px.bar(
            x=importance_values,
            y=feature_names,
            orientation='h',
            title='Feature Importance',
            labels={'x': 'Importance', 'y': 'Features'},
            color=importance_values,
            color_continuous_scale='Viridis'
        )
        
        fig.update_layout(
            xaxis_title="Importance",
            yaxis_title="Features",
            showlegend=False
        )
        
        return fig
    
    def create_price_trends(self, data: pd.DataFrame) -> go.Figure:
        """
        Create price trends over time
        """
        if 'date_listed' not in data.columns:
            return go.Figure()
        
        # Convert date column
        data['date_listed'] = pd.to_datetime(data['date_listed'])
        
        # Group by month and calculate average price
        monthly_data = data.groupby(data['date_listed'].dt.to_period('M'))['price'].agg(['mean', 'count']).reset_index()
        monthly_data['date_listed'] = monthly_data['date_listed'].dt.to_timestamp()
        
        fig = go.Figure()
        
        # Add price trend line
        fig.add_trace(go.Scatter(
            x=monthly_data['date_listed'],
            y=monthly_data['mean'],
            mode='lines+markers',
            name='Average Price',
            line=dict(color=self.color_palette[0], width=3),
            marker=dict(size=8)
        ))
        
        # Add listing count on secondary y-axis
        fig.add_trace(go.Bar(
            x=monthly_data['date_listed'],
            y=monthly_data['count'],
            name='Number of Listings',
            opacity=0.3,
            marker_color=self.color_palette[1],
            yaxis='y2'
        ))
        
        fig.update_layout(
            title='Price Trends and Listing Volume Over Time',
            xaxis_title='Date',
            yaxis_title='Average Price ($)',
            yaxis2=dict(
                title='Number of Listings',
                overlaying='y',
                side='right'
            ),
            hovermode='x unified'
        )
        
        return fig
    
    def create_neighborhood_price_comparison(self, data: pd.DataFrame) -> go.Figure:
        """
        Create neighborhood price comparison boxplot
        """
        fig = px.box(
            data,
            x='neighborhood',
            y='price',
            title='Price Distribution by Neighborhood',
            labels={'price': 'Price ($)', 'neighborhood': 'Neighborhood'}
        )
        
        fig.update_xaxes(tickangle=45)
        fig.update_layout(
            xaxis_title="Neighborhood",
            yaxis_title="Price ($)"
        )
        
        return fig
    
    def create_size_distribution(self, data: pd.DataFrame) -> go.Figure:
        """
        Create property size distribution
        """
        fig = px.histogram(
            data,
            x='square_feet',
            nbins=25,
            title='Property Size Distribution',
            labels={'square_feet': 'Square Feet', 'count': 'Number of Properties'},
            color_discrete_sequence=[self.color_palette[2]]
        )
        
        # Add mean line
        mean_size = data['square_feet'].mean()
        fig.add_vline(
            x=mean_size,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Mean: {mean_size:,.0f} sq ft"
        )
        
        fig.update_layout(
            xaxis_title="Square Feet",
            yaxis_title="Number of Properties",
            showlegend=False
        )
        
        return fig
    
    def create_price_vs_features_scatter(self, data: pd.DataFrame, x_feature: str, color_feature: str = None) -> go.Figure:
        """
        Create scatter plot of price vs selected feature
        """
        fig = px.scatter(
            data,
            x=x_feature,
            y='price',
            color=color_feature,
            title=f'Price vs {x_feature.replace("_", " ").title()}',
            labels={'price': 'Price ($)', x_feature: x_feature.replace("_", " ").title()},
            color_discrete_sequence=self.color_palette
        )
        
        # Add trendline
        fig.add_trace(
            px.scatter(data, x=x_feature, y='price', trendline='ols').data[1]
        )
        
        fig.update_layout(
            xaxis_title=x_feature.replace("_", " ").title(),
            yaxis_title="Price ($)"
        )
        
        return fig
    
    def create_prediction_accuracy_plot(self, y_test: np.ndarray, y_pred: np.ndarray, model_name: str) -> go.Figure:
        """
        Create prediction accuracy scatter plot
        """
        fig = go.Figure()
        
        # Add actual vs predicted scatter
        fig.add_trace(go.Scatter(
            x=y_test,
            y=y_pred,
            mode='markers',
            name='Predictions',
            marker=dict(
                color=self.color_palette[0],
                size=6,
                opacity=0.6
            )
        ))
        
        # Add perfect prediction line
        min_val = min(min(y_test), min(y_pred))
        max_val = max(max(y_test), max(y_pred))
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='red', dash='dash')
        ))
        
        fig.update_layout(
            title=f'Prediction Accuracy - {model_name.replace("_", " ").title()}',
            xaxis_title='Actual Price ($)',
            yaxis_title='Predicted Price ($)',
            showlegend=True
        )
        
        return fig
