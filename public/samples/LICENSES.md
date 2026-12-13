# Sample datasets: sources and licenses

Fathom includes two small public datasets so you can try it without your own file. They are sample
data, not yours, and are shipped with the app (they work offline). Licenses checked 2026-12-12.

## Palmer Penguins (`penguins.csv`)

- **Source:** https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv
  (project page: https://allisonhorst.github.io/palmerpenguins/)
- **License:** CC0 1.0 Universal (public domain dedication), https://creativecommons.org/publicdomain/zero/1.0/.
  "Data are available by CC-0 license in accordance with the Palmer Station LTER Data Policy and the
  LTER Data Access Policy for Type I data."
- **Citations** (requested by the authors):
  - Horst AM, Hill AP, Gorman KB (2020). palmerpenguins: Palmer Archipelago (Antarctica) penguin data.
    R package version 0.1.0. doi:10.5281/zenodo.3960218
  - Gorman KB, Williams TD, Fraser WR (2014). Ecological sexual dimorphism and environmental variability
    within a community of Antarctic penguins (genus *Pygoscelis*). PLoS ONE 9(3):e90081.
    doi:10.1371/journal.pone.0090081
- **Contents:** 344 rows, 8 columns. Fathom's suggested target: `species` (Adelie, Chinstrap, Gentoo).
- **Changes made:** the 19 missing values written as the text `NA` (on 11 rows) are written as empty
  fields, which is how Fathom reads missing values. Nothing else changed.

## Breast Cancer Wisconsin (Diagnostic) (`breast-cancer-wisconsin.csv`)

- **Source:** `wdbc.data` in https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip
  (dataset page: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0),
  https://creativecommons.org/licenses/by/4.0/
- **Citation:** Wolberg W, Mangasarian O, Street N, Street W (1993). Breast Cancer Wisconsin
  (Diagnostic) [Dataset]. UCI Machine Learning Repository. doi:10.24432/C5DW2B
- **Contents:** 569 rows, 32 columns: an ID number, the diagnosis (M = malignant, B = benign) and 30
  measurements of cell nuclei. Fathom's suggested target: `diagnosis`. The `id` column is there on
  purpose: Fathom's pre-flight check should flag it as an ID-like column.
- **Changes made:** added a header row (the original file has none). The names follow `wdbc.names`:
  `id`, `diagnosis`, then radius, texture, perimeter, area, smoothness, compactness, concavity,
  concave_points, symmetry and fractal_dimension, first as `_mean`, then `_se` (standard error), then
  `_worst`. The data rows are unchanged.
- This sample is for learning to use Fathom. It is not medical advice, and a model trained on it is
  not a diagnostic tool.
