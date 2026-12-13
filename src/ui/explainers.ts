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
