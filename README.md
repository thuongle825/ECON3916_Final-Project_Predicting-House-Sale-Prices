# ECON3916_Final-Project

## Predicting King County House Sale Prices
https://econ3916final-projectpredicting-house-sale-prices-g7ohrn2jrr3v.streamlit.app/

## Video
https://youtu.be/lBoCnLJss7I

## The Question
Given a home's living area, bedrooms, bathrooms, year built, condition and zip code, how well can we predict its sale price, and is that good enough for a seller to use when setting an asking price?

## Result
Linear regression predicts sale price within about **16% on average (about $91,000)** on 4,320 test homes it never saw (test R-squared 0.829; 5-fold CV R-squared 0.826, spread 0.004). It slightly beat a random forest (17%, R-squared 0.805).

80% of test homes sold between **22% below and 27% above** the predicted price. For a home predicted at $450,000, that is about $350,000 to

**Recommendation:** use the model for a starting price range, not a final asking price.

## Data 
House Sales in King County, USA (Kaggle): 21,613 sales from May 2014 to May 2015, saved in 'data/kc_house_data.csv'. I dropped 17 homes with impossible values (O bedrooms, O bathrooms, or 33 bedrooms in a 1,620 sq ft home), leaving 21,596.

## Limitations
- The data covers 2014-15 sales only, so predictions are too low for today's market. The model should be retrained on recent sales before use.
- The model can't see renovations, views or lot size.
- Feature importances are predictive, not causal.

## Files
- 'ECON3916_Final-Project_Predicting-House-Sale-Prices.ipynb': cleaning, EDA and modeling
- 'app-py': the Streamlit dashboard
- 'requirements. txt': packages needed to run the dashboard
- 'data/kc_house_data.csv': the dataset

## Q & A
Question and Answers
