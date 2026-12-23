// "What am I looking at?" (M8a): 2-4 plain sentences per scene. Kept together so the wording stays
// consistent with the labels in the scenes ("PCA view (used for boundaries)", "UMAP view (display
// only)", "Approximate") and so the tour can reuse them.

export type SceneId = "cloud" | "boundaries" | "terrain" | "errors";

export const EXPLAINERS: Record<SceneId, readonly string[]> = {
  cloud: [
    "Each dot is one row of your data, coloured by its class. Your table has many columns, so Fathom squeezes them into 3 directions to draw it; rows that are alike usually land close together.",
    "The PCA view (used for boundaries) is a straight-line squeeze that can be undone, which is what lets Fathom draw decision boundaries in it. The UMAP view (display only) often separates groups more clearly, but its distances and directions don't mean anything exact.",
    "Drag to turn the view, scroll to zoom, and click a dot to see its row.",
  ],
  boundaries: [
    "The coloured regions show which class the chosen model would predict at each spot of the PCA view.",
    "This is Approximate: Fathom asks the model about grid points in 3D and fills the squeezed-out columns with typical values, so the picture can disagree with the real model. The panel says by how much.",
    "The glowing points are exact: rows the real model gets wrong, using all their columns.",
  ],
  terrain: [
    "Every model has settings (hyperparameters), like how deep a tree may grow. Fathom tries a grid of two settings and scores each one with cross-validation on the training rows.",
    "The landscape draws those scores: higher ground means a better score. A wide plateau means the model isn't fussy about the setting; a sharp peak means it is.",
    "Held-out rows are never used here, so the final score on them stays honest.",
  ],
  errors: [
    "The rows the model gets wrong, most confident mistakes first. Pick one to see why.",
    "\"Most similar training rows\" are its nearest neighbours in all columns (not in the 3D picture): if they mostly have the other label, the row may be unusual or mislabelled.",
    "The bars show which columns pushed this prediction towards or away from the class it chose, for this one row.",
  ],
};

/** M10b: the same scenes for a number target (regression). Same labels as the scenes ("Bands", "Regions", "Approximate"). */
export const REGRESSION_EXPLAINERS: Record<SceneId, readonly string[]> = {
  cloud: [
    "Each dot is one row of your data, coloured by its target value: dark blue for low values, yellow for high ones. Colours stop changing beyond the 2nd and 98th percentiles, so a few extreme rows don't wash out the rest. Your table has many columns, so Fathom squeezes them into 3 directions to draw it; rows that are alike usually land close together.",
    EXPLAINERS.cloud[1],
    "Drag to turn the view, scroll to zoom, and click a dot to see its row. The range filter on the colour bar shows only rows with values in the range you pick.",
  ],
  boundaries: [
    "The coloured cubes show what the chosen model would predict at each spot of the PCA view. In Bands mode its predictions are cut into 6 bands, each holding a sixth of the training rows, and the cubes mark where one band meets the next; Regions colours every cube by its predicted value.",
    "This is Approximate: Fathom asks the model about grid points in 3D and fills the squeezed-out columns with typical values, so the picture can disagree with the real model. The panel says how often it lands in the same band, and how far off it is on average.",
    "The glowing points are exact: the shown rows with the largest errors (the worst 10%), using all their columns.",
  ],
  terrain: [
    EXPLAINERS.terrain[0],
    "The landscape draws those scores (R²: 1 is perfect, 0 is no better than guessing the average): higher ground means a better score. A wide plateau means the model isn't fussy about the setting; a sharp peak means it is.",
    EXPLAINERS.terrain[2],
  ],
  errors: [
    "The rows the model gets most wrong, largest errors first, in the target's own units. Pick one to see why.",
    "\"Most similar training rows\" are its nearest neighbours in all columns (not in the 3D picture): if their actual values are far from this row's, the row may be unusual or its value mistyped.",
    "The bars show how much each column raised or lowered this one prediction, in the target's units. The chart compares predicted and actual values for held-out rows: dots on the dashed line were predicted exactly.",
  ],
};
