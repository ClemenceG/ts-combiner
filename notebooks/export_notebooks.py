import nbformat
from nbconvert import PythonExporter

# Path to your Jupyter notebook file
notebook_path = './notebooks/2_result_visualization_dynamic.ipynb'

# Read the notebook file
with open(notebook_path, 'r', encoding='utf-8') as f:
    notebook = nbformat.read(f, as_version=4)

# Initialize the Python exporter
exporter = PythonExporter()

# Convert the notebook to Python code
source, _ = exporter.from_notebook_node(notebook)

# Save the extracted code to a .py file
output_path = '2_result_visualization_dynamic.py'
with open(output_path, 'w', encoding='utf-8') as f:
    f.write(source)

print(f"Notebook has been converted to Python script and saved to {output_path}")

# Optionally, you can print the extracted code
print(source)