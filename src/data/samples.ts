// Sample datasets (M8a): two small public datasets shipped in public/samples/ (sources, licenses and
// changes in public/samples/LICENSES.md). Loaded through the normal ingest path, labelled as sample
// data, and precached by the service worker so they work offline.

export type SampleDataset = {
  id: string;
  title: string;
  /** Path on this site. */
  file: string;
  /** Suggested target column (picked automatically after loading). */
  target: string;
  rows: number;
  license: string;
  sourceUrl: string;
  /** The one-line credit shown next to the button. */
  credit: string;
};

export const SAMPLES: readonly SampleDataset[] = [
  {
    id: "penguins",
    title: "Palmer Penguins",
    file: "/samples/penguins.csv",
    target: "species",
    rows: 344,
    license: "CC0 1.0",
    sourceUrl: "https://allisonhorst.github.io/palmerpenguins/",
    credit: "Sample data: Palmer Penguins (Horst, Hill & Gorman; Gorman et al. 2014), CC0. Predict the species (3 classes).",
  },
  {
    id: "breast-cancer",
    title: "Breast Cancer Wisconsin (Diagnostic)",
    file: "/samples/breast-cancer-wisconsin.csv",
    target: "diagnosis",
    rows: 569,
    license: "CC BY 4.0",
    sourceUrl: "https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic",
    credit: "Sample data: Breast Cancer Wisconsin (Diagnostic), UCI, CC BY 4.0, header row added. Predict benign or malignant. Not medical advice.",
  },
];

/** The file name a sample is loaded under (so the app never shows it as one of the user's files). */
export function sampleFileName(s: SampleDataset): string {
  return `${s.file.split("/").pop()} (sample data)`;
}
