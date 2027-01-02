/** Where to read each work the lessons refer to. The keys are the `reference` of the registry; the book covers the rest. */
const PAPERS: Record<string, string> = {
  'Mnih et al. 2015': 'https://www.nature.com/articles/nature14236',
  'van Hasselt et al. 2016': 'https://arxiv.org/abs/1509.06461',
  'Mnih et al. 2016': 'https://arxiv.org/abs/1602.01783',
  'Schulman et al. 2017': 'https://arxiv.org/abs/1707.06347',
  'Schrittwieser et al. 2020': 'https://arxiv.org/abs/1911.08265',
  'Haarnoja et al. 2018': 'https://arxiv.org/abs/1801.01290',
  'Tan 1993': 'https://doi.org/10.1016/B978-1-55860-307-3.50049-6',
  'Yu et al. 2022': 'https://arxiv.org/abs/2103.01955',
  'Sunehag et al. 2018': 'https://arxiv.org/abs/1706.05296',
  'Rashid et al. 2018': 'https://arxiv.org/abs/1803.11485',
  'Bansal et al. 2018': 'https://arxiv.org/abs/1710.03748',
};
const BOOK = 'http://incompleteideas.net/book/the-book-2nd.html';

export const paperUrl = (reference: string): string | undefined => PAPERS[reference] ?? (reference.startsWith('S&B') ? BOOK : undefined);
