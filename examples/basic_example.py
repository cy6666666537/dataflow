# DataFlow Example

import pandas as pd
from dataflow import DataPipeline
from dataflow.data_clean.cleaner import DataCleaner
from dataflow.data_explore.explorer import DataExplorer
from dataflow.visualization.plotter import Plotter

# Load data
df = pd.DataFrame({
    'age': [25, 30, 35, 40, 45, 50],
    'income': [50000, 60000, 70000, 80000, 90000, 100000],
    'category': ['A', 'B', 'A', 'B', 'A', 'B'],
})

# Clean
cleaner = DataCleaner(df)
cleaned = cleaner.clean()

# Explore
explorer = DataExplorer(cleaned)
print(explorer.quick_report())

# Visualize
plotter = Plotter(cleaned)
plotter.distribution_plot()
print('Plots generated!')
