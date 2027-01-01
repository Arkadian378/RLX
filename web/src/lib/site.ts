/** Names and links used across the site. */
export const SITE = {
  name: 'RLX',
  tagline: 'Reinforcement learning, made visible.',
  description:
    'Learn reinforcement learning by watching it happen: every algorithm runs live in your browser, in 2D and 3D, and you can change every parameter while it learns.',
  author: 'Gabriele Ottiglio',
  /** Where the site is published, for the links in previews and in the sitemap: set NEXT_PUBLIC_SITE_URL when building. */
  url: process.env.NEXT_PUBLIC_SITE_URL ?? 'http://localhost:3000',
  repo: 'https://github.com/Arkadian378/RLX',
};

/** What a shared link shows: the title, a line, and the picture made by app/og. Each page needs its own, whole: Next does not merge them. */
export const preview = (title: string, description: string, picture = 'rlx') => ({
  openGraph: { title, description, type: 'website' as const, siteName: SITE.name, images: [{ url: `/og/${picture}.png`, width: 1200, height: 630, alt: title }] },
  twitter: { card: 'summary_large_image' as const },
});

/** Link to a file of the repository on GitHub. */
export const sourceUrl = (path: string) => `${SITE.repo}/blob/main/${path}`;
