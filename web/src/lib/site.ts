/** Names and links used across the site. */
export const SITE = {
  name: 'RLX',
  tagline: 'Reinforcement learning, made visible.',
  description:
    'Learn reinforcement learning by watching it happen: every algorithm runs live in your browser, in 2D and 3D, and you can change every parameter while it learns.',
  author: 'Gabriele Ottiglio',
  repo: 'https://github.com/Arkadian378/RLX',
};

/** Link to a file of the repository on GitHub. */
export const sourceUrl = (path: string) => `${SITE.repo}/blob/main/${path}`;
