import json, os
cells = []
d = "/downloads/fraud/nb_cells"
for f in sorted(os.listdir(d)):
    src = open(os.path.join(d, f)).read()
    if f.endswith(".md"):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)})
    else:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": src.splitlines(keepends=True)})
nb = {"cells": cells,
      "metadata": {"colab": {"provenance": [], "toc_visible": True},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("/downloads/fraud/fraud_sentinel_colab.ipynb", "w"), indent=1)
print("cells:", len(cells))
