import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score

from pathlib import Path
from datetime import date
import base64

st.set_page_config(page_title="Riyadh Hotel Explorer", layout="wide")
folder = Path(__file__).parent
css = (folder / "style.css").read_text(encoding="utf-8")
if (folder / "kafd.png").exists():
    image = base64.b64encode((folder / "kafd.png").read_bytes()).decode()
    css += '.stApp { background-image: linear-gradient(rgba(5,15,35,.40), rgba(5,15,35,.65)), url("data:image/jpeg;base64,' + image + '"); }'
st.markdown("<style>" + css + "</style>", unsafe_allow_html=True)
st.markdown('<h1 class="hero">Riyadh Hotel Explorer</h1><p class="subtitle">Find a hotel and estimate your stay.</p>', unsafe_allow_html=True)

# Load and clean the data
data = pd.read_parquet(folder / 'Riyadh_hotels.parquet').drop_duplicates()
data['price'] = pd.to_numeric(data['price'], errors='coerce')
data['rating'] = pd.to_numeric(data['rating'], errors='coerce')
data['reviews_count'] = pd.to_numeric(data['reviews_count'], errors='coerce')
data['checkin_date'] = pd.to_datetime(data['checkin_date'], errors='coerce')
data['checkout_date'] = pd.to_datetime(data['checkout_date'], errors='coerce')
data['stay_nights'] = (data['checkout_date'] - data['checkin_date']).dt.days

data = data[(data['Source'] == 'Booking.com') & (data['stay_nights'] == 1)]
data = data.dropna(subset=['hotel_id', 'hotel_name', 'price', 'rating', 'reviews_count'])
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

# Hotel information from the cleaned dataset
hotels = data.groupby(['hotel_id', 'hotel_name'], as_index=False).agg(
    rating=('rating', 'median'), reviews_count=('reviews_count', 'median')
).sort_values('hotel_name').reset_index(drop=True)

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader('Stay Details')
        rating = st.slider('Minimum hotel rating', 0.0, 10.0, 8.0, step=0.1)
        reviews = st.number_input('Minimum reviews', min_value=0, value=100, step=10)
        checkin = st.date_input('Check-in date', value=date.today())
        nights = st.number_input('Number of nights', min_value=1, max_value=30, value=1)
        budget = st.number_input('Total budget (0 = no limit)', min_value=0, value=0, step=100)
        clicked = st.button('Find hotels', type='primary')

with right:
    with st.container(border=True):
        st.subheader('Recommended Hotels')
        if clicked:
            candidates = hotels[(hotels['rating'] >= rating) &
                                (hotels['reviews_count'] >= reviews)].copy()
            dates = pd.date_range(checkin, periods=nights)
            results = []
            for _, hotel in candidates.iterrows():
                stay = pd.DataFrame({
                    'rating': hotel['rating'],
                    'reviews_count': hotel['reviews_count'],
                    'weekend': dates.dayofweek.isin([4, 5]).astype(int)
                })
                prices = model.predict(stay[features])
                if (prices <= 0).any():
                    continue
                total = prices.sum()
                if budget == 0 or total <= budget:
                    results.append({'Hotel': hotel['hotel_name'],
                                    'Rating': hotel['rating'],
                                    'Reviews': int(hotel['reviews_count']),
                                    'Nightly price': prices.mean(),
                                    'Total price': total})
            if results:
                ranked = pd.DataFrame(results).sort_values(['Total price', 'Rating'], ascending=[True, False]).head(3)
                for i, (_, hotel) in enumerate(ranked.iterrows(), 1):
                    st.markdown(f"**{i}. {hotel['Hotel']}**")
                    st.write(f"Rating: {hotel['Rating']:.1f}/10 | Reviews: {hotel['Reviews']:,}")
                    st.metric('Estimated total', f"{hotel['Total price']:,.2f}")
                    st.caption(f"Average nightly price: {hotel['Nightly price']:,.2f}")
                    st.divider()
                st.write('Check-out:', (pd.Timestamp(checkin) + pd.Timedelta(days=nights)).date())
            else:
                st.warning('No matching hotels. Try changing your preferences.')
        else:
            st.info('Enter your preferences to find hotels.')
        st.caption('Hotels are filtered by your preferences and ranked by estimated total price. Availability is not checked.')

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
