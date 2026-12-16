import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score

from pathlib import Path
import base64

st.set_page_config(page_title="Riyadh Hotel Explorer", layout="wide")
folder = Path(__file__).parent
css = (folder / "style.css").read_text(encoding="utf-8")
if (folder / "kafd.png").exists():
    image = base64.b64encode((folder / "kafd.png").read_bytes()).decode()
    css += '.stApp { background-image: linear-gradient(rgba(5,15,35,.80), rgba(5,15,35,.65)), url("data:image/jpeg;base64,' + image + '"); }'
st.markdown("<style>" + css + "</style>", unsafe_allow_html=True)
st.markdown('<h1 class="hero">Riyadh Hotel Explorer</h1><p class="subtitle">Estimate your next stay.</p>', unsafe_allow_html=True)

# Load and clean the data
data = pd.read_parquet('Riyadh_hotels.parquet').drop_duplicates()
data['price'] = pd.to_numeric(data['price'], errors='coerce')
data['rating'] = pd.to_numeric(data['rating'], errors='coerce')
data['reviews_count'] = pd.to_numeric(data['reviews_count'], errors='coerce')
data['checkin_date'] = pd.to_datetime(data['checkin_date'], errors='coerce')
data['checkout_date'] = pd.to_datetime(data['checkout_date'], errors='coerce')
data['stay_nights'] = (data['checkout_date'] - data['checkin_date']).dt.days

data = data[(data['Source'] == 'Booking.com') & (data['stay_nights'] == 1)]
data = data.dropna(subset=['hotel_id', 'price', 'rating', 'reviews_count'])
data = data[(data['price'] > 0) & (data['rating'].between(0, 10)) & (data['reviews_count'] >= 0)]
data = data.copy()
data['weekend'] = data['checkin_date'].dt.dayofweek.isin([4, 5]).astype(int)

# Select inputs and target
features = ['rating', 'reviews_count', 'weekend']
X = data[features]
y = data['price']

if data['hotel_id'].nunique() < 5:
    st.error('Not enough distinct hotels to train and test the model.')
    st.stop()

# Keep each hotel in either training or testing, not both
split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train, test = next(split.split(X, y, groups=data['hotel_id']))
X_train, X_test = X.iloc[train], X.iloc[test]
y_train, y_test = y.iloc[train], y.iloc[test]

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

left, right = st.columns(2)
with left:
    with st.container(border=True):
        # User inputs
        st.subheader('Stay Details')
        rating = st.number_input('Hotel rating (out of 10)', min_value=float(X_train['rating'].min()), max_value=float(X_train['rating'].max()), value=float(X_train['rating'].median()))
        reviews = st.number_input('Number of reviews', min_value=int(X_train['reviews_count'].min()), max_value=int(X_train['reviews_count'].max()), value=int(X_train['reviews_count'].median()))
        weekend = st.selectbox('Stay day', ['Weekday', 'Weekend (Friday or Saturday)'])
        
        clicked = st.button('Predict price', type='primary')
        
with right:
    with st.container(border=True):
        st.subheader('Estimated Hotel Price')
        if clicked:
            new_hotel = pd.DataFrame([[rating, reviews, int(weekend != 'Weekday')]], columns=features)
            price = model.predict(new_hotel)[0]
            if price <= 0:
                st.warning('The model returned an invalid price for these inputs.')
            else:
                st.metric('Estimated one-night price', f'{price:,.2f}')
        
        else:
            st.metric('Estimated one-night price', '—')
        st.divider()
        st.write('Prediction model: Linear Regression')
        st.write('Data source: Booking.com')
with st.expander('Model evaluation'):
    # Evaluate on unseen hotels
    st.subheader('Model evaluation')
    st.write('Training observations:', len(X_train))
    st.write('Testing observations:', len(X_test))
    st.write('MAE:', round(mean_absolute_error(y_test, predictions), 2))
    st.write('R²:', round(r2_score(y_test, predictions), 3))
    baseline = [y_train.median()] * len(y_test)
    st.write('Median baseline MAE:', round(mean_absolute_error(y_test, baseline), 2))
    
st.caption('Prices are in the original dataset units. Currency is unverified. This is an educational estimate, not a live quote or future price forecast. Room type and other booking conditions are not included.')
