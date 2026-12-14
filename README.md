# What Drives Life Expectancy? A Cross-Country Analysis

In this project we build a prediction model for life expectancy in 178 countries. We test how it is related to income, health expenditure and urban population.

![Life expectancy compared with income](images/preston_curve.png)

## Main results
- The model explains around 72% of the variation in life expectancy between countries.
- The relationship with income is logarithmic rather than linear: $R^2$ increases from 0.495 to 0.708.
- Our model predicts Bulgaria with a small error: its life expectancy is 1.8 years shorter than predicted.

## Data sources
- **World Bank Open Data**: GDP per capita (PPP), health expenditure per capita, urban population share.
- **WHO Global Health Observatory**: life expectancy at birth.

## Project structure
| Path | Content |
|---|---|
| `life_expectancy.ipynb` | The full analysis |
| `src/data.py` | Downloading, caching and merging the data |
| `src/regression.py` | OLS, gradient descent and R² from scratch |
| `data/` | Saved copies of the data (2019) |
| `images/` | The chart used in this README |

## How to run
Tested with Python 3.12 on Windows.

```powershell
git clone https://github.com/CopyPasteExpert/life-expectancy-analysis.git
cd life-expectancy-analysis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook life_expectancy.ipynb
```

Then select **Run All**. No internet connection is needed for the data, because it is saved in `data/`.

## Author
Ivan Velev. Final exam project for the data science course at SoftUni, December 2026.
