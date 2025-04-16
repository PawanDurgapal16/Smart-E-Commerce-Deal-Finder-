import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import re

# Import custom modules
import data_processor
import sentiment_analyzer
import recommendation_engine
import visualization

# Set page config
st.set_page_config(
    page_title="Smartphone Analysis Platform",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add custom CSS (minimal and using Streamlit's native styling)
st.markdown("""
<style>
    .header-text {
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .subheader-text {
        font-size: 1.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Cache data loading to improve performance
@st.cache_data
def load_and_process_data():
    """Load and process data with caching"""
    # Load data from CSV files
    flipkart_df, amazon_df, cashify_df = data_processor.load_data()
    
    # Combine data for analysis
    combined_df = data_processor.get_combined_data(flipkart_df, amazon_df, cashify_df)
    
    # Analyze sentiment in reviews
    analyzed_df = sentiment_analyzer.analyze_reviews(combined_df)
    
    return flipkart_df, amazon_df, cashify_df, combined_df, analyzed_df

# Main app layout
def main():
    st.markdown("<div class='header-text'>📱 SmartPhone Analysis Platform</div>", unsafe_allow_html=True)
    st.markdown("Analyze sentiment, compare prices, and get personalized smartphone recommendations")
    
    # Load and process data
    with st.spinner("Loading data..."):
        flipkart_df, amazon_df, cashify_df, combined_df, analyzed_df = load_and_process_data()
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.radio("Select a page:", 
                               ["Product Comparison", "Sentiment Analysis", 
                                "Price Analysis", "Recommendations"])
    
    # PRODUCT COMPARISON PAGE
    if app_mode == "Product Comparison":
        st.markdown("<div class='subheader-text'>📊 Product Comparison</div>", unsafe_allow_html=True)
        st.write("Compare smartphones across different e-commerce platforms")
        
        # Create a unique list of brands
        all_brands = sorted(combined_df['Brand'].unique())
        
        # Sidebar filters
        st.sidebar.title("Filters")
        selected_brands = st.sidebar.multiselect("Select Brands", all_brands, default=all_brands[:5])
        
        # Price range slider
        min_price = int(combined_df['Price'].min())
        max_price = int(combined_df['Price'].max())
        price_range = st.sidebar.slider("Price Range (₹)", min_price, max_price, (min_price, max_price))
        
        # Filter data based on selection
        filtered_df = combined_df[
            (combined_df['Brand'].isin(selected_brands)) &
            (combined_df['Price'] >= price_range[0]) &
            (combined_df['Price'] <= price_range[1])
        ]
        
        # Get unique phone models after filtering
        unique_phones = data_processor.get_unique_phones(filtered_df)
        
        if unique_phones.empty:
            st.warning("No phones match your filter criteria. Please adjust the filters.")
        else:
            # Create a dropdown to select phones
            selected_phone_option = st.selectbox(
                "Select a phone to compare:",
                unique_phones['Brand'] + ' ' + unique_phones['Model'] + ' (' + unique_phones['RAM'] + ', ' + unique_phones['Storage'] + ')'
            )
            
            # Get the product ID from the selected option
            selected_index = unique_phones.index[
                (unique_phones['Brand'] + ' ' + unique_phones['Model'] + ' (' + unique_phones['RAM'] + ', ' + unique_phones['Storage'] + ')') == selected_phone_option
            ].tolist()[0]
            selected_phone_id = unique_phones.loc[selected_index, 'Product_ID']
            
            # Get price comparison data
            price_data = data_processor.get_price_comparison(
                selected_phone_id, flipkart_df, amazon_df, cashify_df
            )
            
            # Display comparison results
            if price_data:
                # Create and display price comparison chart
                price_chart = visualization.create_price_comparison_chart(price_data)
                if price_chart:
                    st.plotly_chart(price_chart, use_container_width=True)
                
                # Display platform with lowest price
                min_price_platform = min(price_data, key=lambda x: x['current_price'])
                
                st.success(f"**Best Deal:** {min_price_platform['platform']} offers the lowest price at "
                          f"₹{min_price_platform['current_price']:,.2f} "
                          f"({min_price_platform['discount']:.1f}% off)")
                
                # Create columns for detailed comparison
                cols = st.columns(len(price_data))
                
                for i, platform_data in enumerate(price_data):
                    with cols[i]:
                        st.subheader(platform_data['platform'])
                        st.write(f"**Original Price:** ₹{platform_data['original_price']:,.2f}")
                        st.write(f"**Current Price:** ₹{platform_data['current_price']:,.2f}")
                        st.write(f"**Discount:** {platform_data['discount']:.1f}%")
                
                # Display detailed phone information
                st.subheader("Phone Specifications")
                phone_details = data_processor.get_phone_details(selected_phone_id, combined_df)
                
                if not phone_details.empty:
                    specs = phone_details.iloc[0]
                    
                    spec_cols = st.columns(3)
                    with spec_cols[0]:
                        st.write(f"**Brand:** {specs['Brand']}")
                        st.write(f"**Model:** {specs['Model']}")
                        st.write(f"**RAM:** {specs['RAM']}")
                        st.write(f"**Storage:** {specs['Storage']}")
                    
                    with spec_cols[1]:
                        st.write(f"**Screen Size:** {specs['Screen_Size']}")
                        st.write(f"**Battery:** {specs['Battery']}")
                        st.write(f"**Color:** {specs['Color']}")
                    
                    with spec_cols[2]:
                        st.write(f"**Main Camera:** {specs['Main_Camera']}")
                        st.write(f"**Charging:** {specs['Charging']}")
                
                # Show similar phones
                st.subheader("Similar Phones")
                similar_phones = recommendation_engine.get_similar_phones(
                    selected_phone_id, analyzed_df, num_recommendations=5
                )
                
                if not similar_phones.empty:
                    similar_cols = st.columns(len(similar_phones))
                    
                    for i, (_, phone) in enumerate(similar_phones.iterrows()):
                        with similar_cols[i]:
                            # Using Brand and Model instead of Product_Name
                            st.write(f"**{phone['Brand']} {phone['Model']}**")
                            st.write(f"RAM: {phone['RAM']}")
                            st.write(f"Storage: {phone['Storage']}")
                            st.write(f"Price: ₹{phone['Price']:,.2f}")
                else:
                    st.info("No similar phones found.")
            else:
                st.warning("Price comparison data not available for this phone.")
    
    # SENTIMENT ANALYSIS PAGE
    elif app_mode == "Sentiment Analysis":
        st.markdown("<div class='subheader-text'>🔍 Sentiment Analysis</div>", unsafe_allow_html=True)
        st.write("Analyze customer reviews and sentiment for smartphone features")
        
        # Create a unique list of brands
        all_brands = sorted(combined_df['Brand'].unique())
        
        # Sidebar filters
        st.sidebar.title("Filters")
        selected_brands = st.sidebar.multiselect("Select Brands", all_brands, default=all_brands[:5])
        
        # Filter data based on selection
        filtered_df = combined_df[combined_df['Brand'].isin(selected_brands)]
        
        # Get unique phone models after filtering
        unique_phones = data_processor.get_unique_phones(filtered_df)
        
        if unique_phones.empty:
            st.warning("No phones match your filter criteria. Please adjust the filters.")
        else:
            # Create a dropdown to select phones
            selected_phone_option = st.selectbox(
                "Select a phone to analyze:",
                unique_phones['Brand'] + ' ' + unique_phones['Model'] + ' (' + unique_phones['RAM'] + ', ' + unique_phones['Storage'] + ')'
            )
            
            # Get the product ID from the selected option
            selected_index = unique_phones.index[
                (unique_phones['Brand'] + ' ' + unique_phones['Model'] + ' (' + unique_phones['RAM'] + ', ' + unique_phones['Storage'] + ')') == selected_phone_option
            ].tolist()[0]
            selected_phone_id = unique_phones.loc[selected_index, 'Product_ID']
            
            # Get sentiment summary data
            sentiment_data = sentiment_analyzer.get_phone_sentiment_summary(
                selected_phone_id, analyzed_df
            )
            
            if sentiment_data:
                # Create dashboard layout with columns
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    # Display sentiment distribution chart
                    sentiment_dist_chart = visualization.create_sentiment_distribution_chart(sentiment_data)
                    if sentiment_dist_chart:
                        st.plotly_chart(sentiment_dist_chart, use_container_width=True)
                
                with col2:
                    # Display feature sentiment radar chart
                    radar_chart = visualization.create_sentiment_radar_chart(sentiment_data)
                    if radar_chart:
                        st.plotly_chart(radar_chart, use_container_width=True)
                
                # Display feature analysis in detail
                st.subheader("Feature Analysis")
                feature_cols = st.columns(3)
                
                features = sentiment_data['features']
                feature_names = {
                    'camera': '📷 Camera',
                    'battery': '🔋 Battery',
                    'performance': '⚡ Performance',
                    'display': '📱 Display',
                    'build_quality': '🛠️ Build Quality',
                    'value': '💰 Value for Money'
                }
                
                for i, (feature, score) in enumerate(features.items()):
                    with feature_cols[i % 3]:
                        sentiment_category = "Positive" if score > 0.05 else ("Negative" if score < -0.05 else "Neutral")
                        sentiment_color = "#3CB371" if score > 0.05 else ("#FF6347" if score < -0.05 else "#FFD700")
                        
                        st.markdown(f"**{feature_names.get(feature, feature)}**")
                        st.progress((score + 1) / 2)  # Convert -1 to 1 scale to 0 to 1 for progress bar
                        st.markdown(f"<span style='color:{sentiment_color}'>{sentiment_category}</span> (Score: {score:.2f})", unsafe_allow_html=True)
                
                # Display sample reviews
                st.subheader("Sample Reviews")
                review_tabs = st.tabs(["Positive Reviews", "Negative Reviews"])
                
                with review_tabs[0]:
                    if sentiment_data['positive_reviews']:
                        for i, review in enumerate(sentiment_data['positive_reviews'][:5], 1):
                            st.markdown(f"**Review {i}:**")
                            st.info(review)
                    else:
                        st.info("No positive reviews found.")
                
                with review_tabs[1]:
                    if sentiment_data['negative_reviews']:
                        for i, review in enumerate(sentiment_data['negative_reviews'][:5], 1):
                            st.markdown(f"**Review {i}:**")
                            st.error(review)
                    else:
                        st.info("No negative reviews found.")
            else:
                st.warning("Sentiment data not available for this phone.")
    
    # PRICE ANALYSIS PAGE
    elif app_mode == "Price Analysis":
        st.markdown("<div class='subheader-text'>💰 Price Analysis</div>", unsafe_allow_html=True)
        st.write("Analyze smartphone price trends and forecasts")
        
        # Create a unique list of brands
        all_brands = sorted(combined_df['Brand'].unique())
        
        # Sidebar filters
        st.sidebar.title("Filters")
        selected_brands = st.sidebar.multiselect("Select Brands", all_brands, default=all_brands[:5])
        
        # Price range slider
        min_price = int(combined_df['Price'].min())
        max_price = int(combined_df['Price'].max())
        price_range = st.sidebar.slider("Price Range (₹)", min_price, max_price, (min_price, max_price))
        
        # Filter data based on selection
        filtered_df = combined_df[
            (combined_df['Brand'].isin(selected_brands)) &
            (combined_df['Price'] >= price_range[0]) &
            (combined_df['Price'] <= price_range[1])
        ]
        
        # Get unique phone models after filtering
        unique_phones = data_processor.get_unique_phones(filtered_df)
        
        if unique_phones.empty:
            st.warning("No phones match your filter criteria. Please adjust the filters.")
        else:
            # Create a dropdown to select phones
            selected_phone_option = st.selectbox(
                "Select a phone for price analysis:",
                unique_phones['Brand'] + ' ' + unique_phones['Model'] + ' (' + unique_phones['RAM'] + ', ' + unique_phones['Storage'] + ')'
            )
            
            # Get the product ID from the selected option
            selected_index = unique_phones.index[
                (unique_phones['Brand'] + ' ' + unique_phones['Model'] + ' (' + unique_phones['RAM'] + ', ' + unique_phones['Storage'] + ')') == selected_phone_option
            ].tolist()[0]
            selected_phone_id = unique_phones.loc[selected_index, 'Product_ID']
            
            # First show current price comparison
            st.subheader("Current Prices")
            price_data = data_processor.get_price_comparison(
                selected_phone_id, flipkart_df, amazon_df, cashify_df
            )
            
            if price_data:
                # Create and display price comparison chart
                price_chart = visualization.create_price_comparison_chart(price_data)
                if price_chart:
                    st.plotly_chart(price_chart, use_container_width=True)
                
                # Show price trend forecast
                st.subheader("Price Trend Analysis")
                price_trend_data = data_processor.generate_price_trends(selected_phone_id, combined_df)
                
                if price_trend_data:
                    trend_chart = visualization.create_price_trend_chart(price_trend_data)
                    if trend_chart:
                        st.plotly_chart(trend_chart, use_container_width=True)
                    
                    # Price prediction insights
                    st.subheader("Price Prediction Insights")
                    st.info(f"**Best time to buy:** {price_trend_data['best_time']}")
                    st.info(f"**Expected price:** ₹{price_trend_data['expected_price']:,.2f}")
                    
                    # Calculate potential savings
                    min_current_price = min(item['current_price'] for item in price_data)
                    potential_savings = min_current_price - price_trend_data['expected_price']
                    
                    if potential_savings > 0:
                        st.success(f"**Potential savings:** ₹{potential_savings:,.2f} ({(potential_savings/min_current_price)*100:.1f}%)")
                    else:
                        st.warning("Prices are expected to rise. Consider buying now.")
                else:
                    st.warning("Price trend data not available for this phone.")
            else:
                st.warning("Price data not available for this phone.")
            
            # Platform discount comparison
            st.subheader("Platform Discount Comparison")
            platform_discount_chart = visualization.create_platform_discount_comparison(combined_df)
            if platform_discount_chart:
                st.plotly_chart(platform_discount_chart, use_container_width=True)
    
    # RECOMMENDATIONS PAGE
    elif app_mode == "Recommendations":
        st.markdown("<div class='subheader-text'>🎯 Personalized Recommendations</div>", unsafe_allow_html=True)
        st.write("Get smartphone recommendations based on your preferences")
        
        # Sidebar filters
        st.sidebar.title("Preferences")
        
        # Brand preferences
        all_brands = sorted(combined_df['Brand'].unique())
        selected_brands = st.sidebar.multiselect("Preferred Brands", all_brands, default=all_brands[:5])
        
        # Price range slider
        min_price = int(combined_df['Price'].min())
        max_price = int(combined_df['Price'].max())
        price_range = st.sidebar.slider("Budget Range (₹)", min_price, max_price, (min_price, max_price))
        
        # Feature importance
        st.sidebar.subheader("Feature Importance")
        st.sidebar.write("Rate the importance of each feature (1-10):")
        
        camera_imp = st.sidebar.slider("📷 Camera", 1, 10, 5) / 10
        battery_imp = st.sidebar.slider("🔋 Battery", 1, 10, 5) / 10
        performance_imp = st.sidebar.slider("⚡ Performance", 1, 10, 5) / 10
        display_imp = st.sidebar.slider("📱 Display", 1, 10, 5) / 10
        build_quality_imp = st.sidebar.slider("🛠️ Build Quality", 1, 10, 5) / 10
        value_imp = st.sidebar.slider("💰 Value for Money", 1, 10, 5) / 10
        
        # Normalize weights to sum to 1
        total_weight = camera_imp + battery_imp + performance_imp + display_imp + build_quality_imp + value_imp
        
        feature_preferences = {
            'camera_sentiment': camera_imp / total_weight * 0.9,
            'battery_sentiment': battery_imp / total_weight * 0.9,
            'performance_sentiment': performance_imp / total_weight * 0.9,
            'display_sentiment': display_imp / total_weight * 0.9,
            'build_quality_sentiment': build_quality_imp / total_weight * 0.9,
            'value_sentiment': value_imp / total_weight * 0.9,
            'price': 0.1  # Always keep price as a factor
        }
        
        # Other specifications
        st.sidebar.subheader("Minimum Specifications")
        min_ram_options = ["Any", "4GB", "6GB", "8GB", "12GB"]
        min_ram = st.sidebar.selectbox("Minimum RAM", min_ram_options)
        
        min_storage_options = ["Any", "64GB", "128GB", "256GB", "512GB", "1TB"]
        min_storage = st.sidebar.selectbox("Minimum Storage", min_storage_options)
        
        # Convert "Any" to None for filtering
        min_ram = None if min_ram == "Any" else min_ram
        min_storage = None if min_storage == "Any" else min_storage
        
        # Apply filters
        filters = {
            'brands': selected_brands,
            'min_price': price_range[0],
            'max_price': price_range[1],
            'min_ram': min_ram,
            'min_storage': min_storage
        }
        
        # Get recommendations
        with st.spinner("Generating recommendations..."):
            recommendations = recommendation_engine.get_recommendations(
                analyzed_df,
                feature_preferences=feature_preferences,
                num_recommendations=10,
                filters=filters
            )
        
        # Display feature importance visualization
        col1, col2 = st.columns([1, 2])
        
        with col1:
            # Display feature importance chart
            feature_importance_chart = visualization.create_feature_importance_chart(feature_preferences)
            if feature_importance_chart:
                st.plotly_chart(feature_importance_chart)
        
        with col2:
            # Display recommendations summary
            if recommendations.empty:
                st.warning("No phones match your preferences. Try adjusting your filters.")
            else:
                st.subheader(f"Top {len(recommendations)} Recommendations")
                st.write("Based on your preferences, here are your personalized smartphone recommendations:")
        
        # Display recommendations in a nice grid
        if not recommendations.empty:
            # Display each recommendation in a card
            for i in range(0, len(recommendations), 2):
                cols = st.columns(2)
                
                for j in range(2):
                    idx = i + j
                    if idx < len(recommendations):
                        phone = recommendations.iloc[idx]
                        with cols[j]:
                            st.markdown(f"### {idx+1}. {phone['Brand']} {phone['Model']}")
                            
                            # Specifications
                            specs_cols = st.columns(2)
                            with specs_cols[0]:
                                st.write(f"**RAM:** {phone['RAM']}")
                                st.write(f"**Storage:** {phone['Storage']}")
                                st.write(f"**Price:** ₹{phone['Price']:,.2f}")
                            
                            with specs_cols[1]:
                                st.write(f"**Screen Size:** {phone['Screen_Size']}")
                                st.write(f"**Battery:** {phone['Battery']}")
                                st.write(f"**Camera:** {phone['Main_Camera']}")
                            
                            # Sentiment score
                            sentiment_score = phone['Sentiment_Score']
                            sentiment_category = "Positive" if sentiment_score > 0.05 else ("Negative" if sentiment_score < -0.05 else "Neutral")
                            sentiment_color = "#3CB371" if sentiment_score > 0.05 else ("#FF6347" if sentiment_score < -0.05 else "#FFD700")
                            
                            st.write("**User Sentiment:**")
                            st.progress((sentiment_score + 1) / 2)  # Convert -1 to 1 scale to 0 to 1 for progress bar
                            st.markdown(f"<span style='color:{sentiment_color}'>{sentiment_category}</span> (Score: {sentiment_score:.2f})", unsafe_allow_html=True)
                            
                            st.markdown("---")

# Run the app
if __name__ == "__main__":
    main()
