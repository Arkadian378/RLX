/** What the views show; chosen in the toolbar above the grid. */
export interface ViewOptions {
  dim: '2d' | '3d';
  /** Colour tiles by V(s), split them into Q(s, a) triangles, show the eligibility traces, or leave them plain. */
  layer: 'values' | 'q' | 'trace' | 'plain';
  arrows: boolean;
  trail: boolean;
  labels: boolean;
}

export const DEFAULT_VIEW: ViewOptions = { dim: '3d', layer: 'values', arrows: true, trail: true, labels: true };
