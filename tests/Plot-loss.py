import matplotlib.pyplot as plt
import pandas as pd
import yaml
import sys
from pathlib import Path


if len(sys.argv) != 2:
    print(f"Syntax: python3 {sys.argv[0]} <yaml_config_file_path>")
    exit()
    
yaml_config_file_path = sys.argv[1]

conf = yaml.safe_load(Path(yaml_config_file_path).read_text())

data = conf['data']

title = conf['title']

output = conf['output']

# Plot
fig, ax = plt.subplots(figsize=(8, 8))

for label in data.keys():
    
    test_data = data[label]
    
    df = pd.read_csv(test_data['file'])

    x_column = test_data['x-column']
    y_column = test_data['y-column']

    df = df[[x_column, y_column]]
    
    y_min = df[y_column].min()
    y_argmin_ix = df[y_column].argmin()
    x_min = df[x_column].loc[df.index[y_argmin_ix]]
    #print(y_min, x_min)
  
    color = next(ax._get_lines.prop_cycler)['color']

    ax.plot(df[x_column], df[y_column], label=label, color=color)
    ax.plot(x_min, y_min, marker='o', color=color)
    ax.set_xlabel('Round')
    ax.set_ylabel('Loss')

ax.set_title(title)
ax.legend()

plt.savefig(output)
plt.show()